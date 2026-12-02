"""匯出固定 prompt 數的推論圖。"""
import argparse

from torch_model import ROOT, backend, torch

OUTPUT = ROOT / "output"
SIDE = 448


class Inference(torch.nn.Module):
    def __init__(self, model, n, side=SIDE):
        super().__init__()
        self.model = model
        self.side = side
        self.merge = 0 if n > 1 else -1
        masked = torch.zeros((1, 2 * (side // 16) ** 2), dtype=torch.bool)
        masked[:, masked.shape[1] // 2:] = True
        self.register_buffer("masked", masked)
        self.register_buffer("seg_type", torch.ones((n, 1), dtype=torch.uint8))

    def forward(self, images, masks):
        pred, _ = self.model(images, masks, bool_masked_pos=self.masked,
                             seg_type=self.seg_type, merge_between_batch=self.merge)
        return self.model.unpatchify(pred)[0:1, :, self.side:, :]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, choices=(1, 2, 4, 8), required=True)
    n = parser.parse_args().n
    torch.set_num_threads(4)
    model = Inference(backend().service._predictor.model.cpu(), n).eval()
    shape = (n, 3, SIDE * 2, SIDE)
    path = OUTPUT / "onnx" / f"seggpt_n{n}.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.onnx")
    with torch.no_grad():
        torch.onnx.export(model, (torch.zeros(shape), torch.zeros(shape)), str(temporary),
                          input_names=["images", "masks"], output_names=["pred"],
                          dynamo=False, opset_version=17)
    temporary.replace(path)
    print(f"已匯出 {path}")


if __name__ == "__main__":
    main()
