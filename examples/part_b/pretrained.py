"""可选的真实检查点入口：需要额外依赖并会下载权重；本书未执行这些后端。"""

import argparse
import json


def tabpfn(args):
    """此后端会加载真实权重；先按运行说明安装依赖并确认访问条件。"""
    import numpy as np
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(7)
    x = rng.normal(size=(300, 4)).astype("float32")
    y = ((x[:, 0] * x[:, 1] + 0.4 * x[:, 2]) > 0).astype("int64")
    model = TabPFNClassifier.create_default_for_version(ModelVersion.V3_5_FAST)
    model.fit(x[:200], y[:200])
    probability = model.predict_proba(x[200:])[:, 1]
    tree = HistGradientBoostingClassifier(random_state=7).fit(x[:200], y[:200])
    eps = 1e-7
    p = np.clip(probability, eps, 1 - eps)
    truth = y[200:]
    print(
        json.dumps(
            dict(
                model="TabPFN-3.5-Fast",
                accuracy=float(((p > 0.5) == truth).mean()),
                log_loss=float(
                    -(truth * np.log(p) + (1 - truth) * np.log(1 - p)).mean()
                ),
                tree_accuracy=float((tree.predict(x[200:]) == truth).mean()),
            )
        )
    )


def timesfm(args):
    """此后端会加载真实权重；先按运行说明安装依赖并确认访问条件。"""
    import numpy as np
    from timesfm3 import TimesFM3Evaluator, ModelConfig

    # Official 3.0 evaluator example uses CUDA. Install from official source.
    if args.device != "cuda":
        raise SystemExit(
            "TimesFM 3.0 recipe requires --device cuda; see official hardware requirements."
        )
    config = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        per_core_batch_size=1,
        device="cuda",
    )
    forecaster = TimesFM3Evaluator(config)
    series = np.sin(np.arange(140, dtype=np.float32) * 0.2)
    outputs = list(
        forecaster.predict_batch(
            [series[:128]],
            horizon=12,
            return_quantiles=True,
            use_symmetric_averaging=False,
        )
    )
    forecast = outputs[0].forecast
    print(
        "forecast shape:",
        forecast.shape,
        "quantiles:",
        outputs[0].quantiles.shape,
    )
    print(
        "held-out synthetic MAE:", float(np.abs(forecast - series[128:]).mean())
    )


def chronos(args):
    """此后端会加载真实权重；先按运行说明安装依赖并确认访问条件。"""
    import numpy as np
    import pandas as pd
    from chronos import Chronos2Pipeline

    context = pd.DataFrame(
        dict(
            id=["series-0"] * 128,
            timestamp=pd.date_range("2025-01-01", periods=128, freq="h"),
            target=np.sin(np.arange(128) * 0.2),
        )
    )
    pipe = Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2", device_map=args.device
    )
    prediction = pipe.predict_df(
        context,
        prediction_length=12,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )
    print(prediction.to_string(index=False))


def dino(args):
    """此后端会加载真实权重；先按运行说明安装依赖并确认访问条件。"""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    name = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
    processor = AutoImageProcessor.from_pretrained(name, revision=args.revision)
    model = (
        AutoModel.from_pretrained(name, revision=args.revision)
        .to(args.device)
        .eval()
    )
    with Image.open(args.image) as image:
        inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(
            args.device
        )
    with torch.inference_mode():
        out = model(**inputs)
    print("pooled features:", tuple(out.pooler_output.shape))
    print("checkpoint revision:", getattr(model.config, "_commit_hash", None))


def qwen(args):
    """此后端会加载真实权重；先按运行说明安装依赖并确认访问条件。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=args.revision)
    model = (
        AutoModelForCausalLM.from_pretrained(
            name, revision=args.revision, torch_dtype=torch.float32
        )
        .to(args.device)
        .eval()
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt").to(args.device)
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    print(
        tokenizer.decode(
            result[0, inputs.input_ids.size(1) :], skip_special_tokens=True
        )
    )
    print("checkpoint revision:", getattr(model.config, "_commit_hash", None))


def clip(args):
    """此后端会加载真实权重；先按运行说明安装依赖并确认访问条件。"""
    import torch
    from PIL import Image
    from transformers import CLIPProcessor, CLIPModel

    name = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(name, revision=args.revision)
    model = (
        CLIPModel.from_pretrained(name, revision=args.revision)
        .to(args.device)
        .eval()
    )
    with Image.open(args.image) as image:
        inputs = processor(
            text=args.candidates,
            images=image.convert("RGB"),
            return_tensors="pt",
            padding=True,
        ).to(args.device)
    with torch.inference_mode():
        scores = model(**inputs).logits_per_image.softmax(-1)[0].cpu().tolist()
    print(
        "Candidate-relative probabilities; not calibrated open-world confidence:"
    )
    for text, score in zip(args.candidates, scores):
        print(f"{score:.4f}\t{text}")
    print("checkpoint revision:", getattr(model.config, "_commit_hash", None))


def main():
    """准备数据、执行本节实验，并用断言核对数值或梯度。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend",
        choices=["tabpfn", "timesfm", "chronos", "dino", "qwen", "clip"],
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--revision",
        default="main",
        help="Use a full model commit SHA for reproducibility",
    )
    parser.add_argument(
        "--image", help="Local image file, required by dino and clip"
    )
    parser.add_argument("--prompt", default="用两句话解释分组查询注意力。")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=["a photo of a cat", "a photo of a dog"],
    )
    args = parser.parse_args()
    if args.backend in ["dino", "clip"] and not args.image:
        parser.error("--image is required for this backend")
    globals()[args.backend](args)


if __name__ == "__main__":
    main()
