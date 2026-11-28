import torch
import torch.nn as nn
from transformers import WhisperModel, AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

class SemanticSoftPrompt(nn.Module):
    """
    Abstract Semantic Prompts injected into layers 12-24 of the Speech Encoder
    Based on PromptST (P-Tuning v2 style for Speech representations).
    """
    def __init__(self, num_layers=12, prompt_len=40, hidden_dim=768):
        super().__init__()
        self.num_layers = num_layers
        self.prompt_len = prompt_len
        self.hidden_dim = hidden_dim
        # Learnable prefix embeddings for Key and Value across upper layers
        self.prefix_tokens = nn.Parameter(
            torch.randn(num_layers, 2, prompt_len, hidden_dim) * 0.02
        )

    def get_prompt(self, layer_idx: int, batch_size: int):
        """Returns (K_prompt, V_prompt) for a specific upper layer expanded to batch_size."""
        # layer_idx relative to upper block (0 to 11 for layers 12 to 23)
        prefix = self.prefix_tokens[layer_idx] # [2, prompt_len, hidden_dim]
        k_prompt = prefix[0].unsqueeze(0).expand(batch_size, -1, -1)
        v_prompt = prefix[1].unsqueeze(0).expand(batch_size, -1, -1)
        return k_prompt, v_prompt


class ModalityConnector(nn.Module):
    """
    1D-Convolutional Downsampler + 2-Layer MLP Projector
    Compresses temporal dimension by 2x and projects speech_dim -> llm_dim
    """
    def __init__(self, speech_dim=768, llm_dim=2048):
        super().__init__()
        # Downsample along time dimension: stride 2
        self.downsampler = nn.Conv1d(
            in_channels=speech_dim,
            out_channels=speech_dim,
            kernel_size=3,
            stride=2,
            padding=1
        )
        self.projector = nn.Sequential(
            nn.Linear(speech_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim)
        )

    def forward(self, speech_hidden_states):
        # [Batch, Time, Dim] -> [Batch, Dim, Time]
        x = speech_hidden_states.transpose(1, 2)
        x = self.downsampler(x)
        # [Batch, Dim, Time] -> [Batch, Time, Dim]
        x = x.transpose(1, 2)
        return self.projector(x)


class SemanticPromptedSpeechLLM(nn.Module):
    """
    SP-SLLM Architecture:
    Frozen Whisper Encoder + Semantic Soft Prompts + Modality Connector + LoRA LLM Backend
    """
    def __init__(
        self,
        whisper_name="openai/whisper-small",
        llm_name="meta-llama/Llama-3.2-3B-Instruct",
        prompt_len=40,
        lora_r=16,
        lora_alpha=32
    ):
        super().__init__()
        
        # 1. Speech Frontend (Frozen)
        print(f"Loading speech encoder from {whisper_name}...")
        whisper = WhisperModel.from_pretrained(whisper_name)
        self.speech_encoder = whisper.encoder
        for param in self.speech_encoder.parameters():
            param.requires_grad = False
            
        speech_dim = self.speech_encoder.config.d_model
        
        # 2. Semantic Soft Prompts (Trainable: ~1.2M params)
        self.semantic_prompts = SemanticSoftPrompt(
            num_layers=12,
            prompt_len=prompt_len,
            hidden_dim=speech_dim
        )
        
        # 3. Modality Connector (Trainable: ~5M params)
        # For Llama-3.2-3B, hidden_size is 3072; for Qwen2.5-3B, it's 2048.
        llm_dim = 3072 if "Llama" in llm_name else 2048
        self.connector = ModalityConnector(speech_dim=speech_dim, llm_dim=llm_dim)
        
        # 4. LLM Backend (Frozen Base + Trainable LoRA: ~25M params)
        print(f"Loading LLM backend with LoRA from {llm_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        base_llm = AutoModelForCausalLM.from_pretrained(
            llm_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto"
        )
        
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        self.llm = get_peft_model(base_llm, lora_config)
        self.llm.print_trainable_parameters()

    def forward(self, input_features, labels=None):
        """
        input_features: [Batch, 80, 3000] Mel-spectrogram from WhisperProcessor
        labels: [Batch, Seq_len] Tokenized target text
        """
        batch_size = input_features.shape[0]
        
        # Pass through speech encoder
        encoder_outputs = self.speech_encoder(input_features)
        speech_hidden = encoder_outputs.last_hidden_state # [Batch, Time, 768]
        
        # Project speech tokens to LLM space
        speech_embeds = self.connector(speech_hidden) # [Batch, Time/2, LLM_Dim]
        
        if labels is not None:
            # Embed target text tokens
            label_embeds = self.llm.get_input_embeddings()(labels)
            
            # Concatenate [Speech_Embeds, Target_Embeds]
            inputs_embeds = torch.cat([speech_embeds, label_embeds], dim=1)
            
            # Mask out speech tokens from loss calculation with -100
            speech_len = speech_embeds.shape[1]
            ignore_labels = torch.full((batch_size, speech_len), -100, dtype=labels.dtype, device=labels.device)
            full_labels = torch.cat([ignore_labels, labels], dim=1)
            
            outputs = self.llm(inputs_embeds=inputs_embeds, labels=full_labels)
            return outputs
        else:
            return speech_embeds
