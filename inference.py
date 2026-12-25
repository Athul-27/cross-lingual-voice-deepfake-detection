import torch
import torchaudio
import torchvision.transforms as T
import torch.nn.functional as F
from transformers import ViTForImageClassification
import os

def predict_audio_deepfake(audio_path, model_path="saved_models/best_vit_deepfake_model.pth"):
    # 1. Setup Device and Load Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize the architecture
    model = ViTForImageClassification.from_pretrained(
        'google/vit-base-patch16-224',
        num_labels=2, 
        ignore_mismatched_sizes=True
    )
    
    # Load your trained weights
    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at {model_path}")
        return None, None
        
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # 2. Pipeline Parameters (Matching your training configuration)
    target_sr = 16000
    target_length = int(target_sr * 4.0) # 4 seconds
    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sr, n_fft=1024, hop_length=512, n_mels=128
    )
    amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
    resize = T.Resize((224, 224), antialias=True)

    try:
        # 3. Load & Preprocess Audio
        waveform, sr = torchaudio.load(audio_path)
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Resample
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler(waveform)

        # Remove Silence
        energy = torch.abs(waveform)
        mask = energy > 0.01
        if mask.any():
            indices = torch.where(mask)[1]
            waveform = waveform[:, indices[0]:indices[-1]]

        # Pad or Truncate to 4 seconds
        if waveform.shape[1] > target_length:
            waveform = waveform[:, :target_length]
        elif waveform.shape[1] < target_length:
            padding = target_length - waveform.shape[1]
            waveform = F.pad(waveform, (0, padding))

        # 4. Generate Spectrogram "Image" for ViT
        mel_spec = mel_spectrogram(waveform)
        mel_spec_db = amplitude_to_db(mel_spec)
        
        # Normalize to [0, 1] range
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
        
        # Resize to 224x224 and expand to 3 channels (RGB)
        mel_spec_resized = resize(mel_spec_db)
        image_tensor = mel_spec_resized.repeat(3, 1, 1).unsqueeze(0).to(device)

        # 5. Model Inference
        with torch.no_grad():
            # Use autocast if CUDA is available, otherwise run standard inference
            if torch.cuda.is_available():
                with torch.amp.autocast('cuda'):
                    outputs = model(image_tensor).logits
            else:
                outputs = model(image_tensor).logits
                
            probs = torch.nn.functional.softmax(outputs, dim=1)
        
        # Index 1 = Fake, Index 0 = Real (Adjust if your label mapping is different)
        fake_prob = probs[0][1].item() * 100
        real_prob = probs[0][0].item() * 100
        
        prediction = "FAKE" if fake_prob > 50 else "REAL"
        confidence = max(fake_prob, real_prob)
        
        return prediction, confidence

    except Exception as e:
        print(f"Error processing audio file: {e}")
        return None, None