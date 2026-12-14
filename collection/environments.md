# Collection environments

The CPU reproduction environment is defined only by the root
`requirements.txt`. Collection campaigns use separate GPU environments.

## Shared A100, H100, and L40S inference

- Python 3.12
- PyTorch 2.12.0 for A100; 2.11.0 for H100 and L40S
- CUDA 13.0 for A100; CUDA 12.8 for H100 and L40S
- transformers 5.13.0
- diffusers compatible with the model adapters
- nvidia-ml-py

The recorded drivers were 580.126.09, 570.124.06, and 575.57.08,
respectively.

## Held-out model-family L40S inference

- Python 3.12
- PyTorch 2.11.0+cu128
- diffusers 0.39.0
- transformers 5.13.0
- accelerate, peft 0.19.1, safetensors 0.8.0, nvidia-ml-py

## A10G inference

- PyTorch 2.11.0
- CUDA 13.0
- transformers 5.12.1
- diffusers with the listed pipelines
- nvidia-ml-py

The recorded driver was 580.126.16. Clock locking requires permission to use
`nvidia-smi -lgc`.

## V100 FSDP, DDP, multi-GPU inference, and A100 training

- PyTorch 2.5.1 with distributed and FSDP support
- CUDA 12.1
- PyYAML
- nvidia-ml-py
- diffusers and transformers for model loading

## Quantization

- The matching inference environment above
- TensorRT 11.1.0.106
- ONNX
- nvidia-ml-py

The collection launchers coordinate TensorRT export, build, dispatch checks and measurements. Engines and weights must stay local.
