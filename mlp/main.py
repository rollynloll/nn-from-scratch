import argparse
import numpy as np
import os

from .models.mlp import MLP
from .utils.loss import CrossEntropyLoss
from .dataloader.dataloader_iris import load_iris_data, IrisDataLoader
from .training.training import Trainer
from .inference.inference import Inference
from .configs.HyperParams import HyperParams


def parse_input(value):
    # Case 1: 파일 경로
    if os.path.isfile(value):
        try:
            return np.loadtxt(value, delimiter=",")
        except Exception as e:
            raise argparse.ArgumentTypeError(f"CSV 파일 읽기 실패: {e}")

    # Case 2: raw CSV 문자열
    try:
        values = [float(x.strip()) for x in value.split(",")]
        return np.array(values)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"raw CSV 파싱 실패: {e}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=["train", "infer"], required=True)
    parser.add_argument('--epochs', type=int, help="training epochs")
    parser.add_argument('--input', type=parse_input, help="inference input (CSV string or file)")
    parser.add_argument('--checkpoint', type=str, default="checkpoints/epoch_50.pkl")
    return parser.parse_args()


def main():
    args = parse_args()
    hp = HyperParams()

    if args.mode == "train":
        epochs = args.epochs if args.epochs is not None else hp.epochs

        print("Learning Model, Loss Function Loading...")
        model = MLP(hp.layer_dims)
        loss_fn = CrossEntropyLoss()
        print("success")

        print("Iris DataLoader Loading...")
        train_X, test_X, train_y, test_y = load_iris_data()
        train_loader = IrisDataLoader(train_X, train_y, batch_size=hp.batch_size)
        val_loader = IrisDataLoader(test_X, test_y, batch_size=hp.batch_size)
        print("success")

        trainer = Trainer(model, loss_fn, hp.lr, train_loader, val_loader, epochs)
        trainer.train()
        trainer.visualize()

    elif args.mode == "infer":
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ckpt_path = os.path.join(base_dir, "checkpoints", os.path.basename(args.checkpoint))
        ckpt_path = os.path.normpath(ckpt_path)

        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        infer = Inference(ckpt_path)

        if args.input is None:
            raise ValueError("Inference input is missing. Please provide --input argument.")

        input_array = args.input.reshape(1, -1)
        if input_array.shape[1] != hp.layer_dims[0]:
            raise ValueError(
                f"입력 차원이 맞지 않습니다. expected: {hp.layer_dims[0]} / got: {input_array.shape[1]}"
            )

        preds, probs = infer.predict(input_array)
        print(f"📌 예측 클래스: {preds}")
        print(f"🔢 softmax 확률: {probs}")

    else:
        raise ValueError("mode는 'train' 또는 'infer' 여야 합니다.")


if __name__ == "__main__":
    main()
