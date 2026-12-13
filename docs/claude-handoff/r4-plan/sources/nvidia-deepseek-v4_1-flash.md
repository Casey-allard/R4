# nvidia / deepseek-v4.1-flash

# DeepSeek-V4.1-Flash   [Skip link to DeepSeek-V4.1-Flash](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#deepseek-v41-flash)

## Description   [Skip link to Description](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#description)

DeepSeek-V4.1-Flash is a multimodal mixture-of-experts model from DeepSeek-AI that accepts text and images, generates text autoregressively, supports a combined context of up to one million tokens, and provides continuously controllable reasoning effort.

_This model is ready for commercial or non-commercial use._

## Third-Party Community Consideration:   [Skip link to Third-Party Community Consideration:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#third-party-community-consideration)

This model is not owned or developed by NVIDIA. This model has been developed and built to a third-party's requirements for this application and use case; see link to Non-NVIDIA [DeepSeek-V4.1-Flash Model Card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

## License and Terms of Use:   [Skip link to License and Terms of Use:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#license-and-terms-of-use)

**GOVERNING TERMS**: This trial service is governed by the [NVIDIA API Trial Terms of Service](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf); and the use of this model is governed by the [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/). ADDITIONAL INFORMATION: The base model DeepSeek V4.1 Flash is governed by the [MIT License](https://huggingface.co/datasets/choosealicense/licenses/blob/main/markdown/mit.md).

## Deployment Geography:   [Skip link to Deployment Geography:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#deployment-geography)

Global

## Use Case:   [Skip link to Use Case:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#use-case)

**Use Case:** DeepSeek-V4.1-Flash is intended for long-context multimodal reasoning, coding, document understanding, and tool-using agentic applications that consume text and images and generate text.

## Release Date:   [Skip link to Release Date:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#release-date)

**Build.NVIDIA.com:** 09/18/2026 via [link](https://build.nvidia.com/deepseek-ai/deepseek-v4.1-flash)

**Huggingface:** 09/10/2026 via [link](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

## Reference(s):   [Skip link to Reference(s):](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#references)

**References:**

- [DeepSeek-V4.1-Flash Technical Report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- [DeepSeek Recipe](https://github.com/deepseek-ai/deepseek-recipe)
- [DeepSeek Homepage](https://www.deepseek.com/)

## Model Architecture:   [Skip link to Model Architecture:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#model-architecture)

**Architecture Type:** Transformer

**Network Architecture:** Mixture-of-Experts

**Total Parameters:** 552B

**Active Parameters:** 8B (prefill), 16B (decode)

**Vocabulary Size:** 129,280

### Input:   [Skip link to Input:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#input)

**Input Types:** Image, Text

**Input Formats:** Red, Green, Blue (RGB), String

**Input Parameters:** Two-Dimensional (2D), One-Dimensional (1D)

**Other Input Properties:** The vision configuration supports up to 1,024 image tokens and specifies a minimum image area of 295,936 pixels; the reference encoder supports interleaved image and text content.

### Output:   [Skip link to Output:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#output)

**Output Types:** Text

**Output Format:** String

**Output Parameters:** One-Dimensional (1D)

**Other Output Properties:** Combined input and output context length is 1,048,576 tokens; the prompt protocol supports thinking content, tool calls, and structured API responses.

**Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions.**

## Software Integration:   [Skip link to Software Integration:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#software-integration)

**Runtime Engines:**

- **Transformers:** 5.6.0
- **vLLM**

**Supported Hardware:**

- **NVIDIA Blackwell:** B100, B200, GB200
- **NVIDIA Hopper:** H200

**Preferred Operating Systems:** Linux

**The integration of foundation and fine-tuned models into AI systems requires additional testing using use-case-specific data to ensure safe and effective deployment. Following the V-model methodology, iterative testing and validation at both unit and system levels are essential to mitigate risks, meet technical and functional requirements, and ensure compliance with safety and ethical standards before deployment.**

## Model Version(s)   [Skip link to Model Version(s)](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#model-versions)

DeepSeek-V4.1-Flash v4.1

## Training, Testing, and Evaluation Datasets:   [Skip link to Training, Testing, and Evaluation Datasets:](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#training-testing-and-evaluation-datasets)

### Training Dataset   [Skip link to Training Dataset](https://docs.api.nvidia.com/nim/reference/nvidia-deepseek-v4_1-flash\#training-dataset)

**Data Modality:** Image, Text

**Image Training Data Size:** Undisclosed

**Text Training Data Size:** Undisclosed

**Training Data Collection:** Undisclosed

**Training Labeling:** 
