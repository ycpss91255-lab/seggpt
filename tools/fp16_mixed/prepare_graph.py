"""以 ORT CPU 的基本最佳化將固定形狀圖正規化為標準 ONNX。"""
import argparse

import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = args.destination
    ort.InferenceSession(args.source, options, providers=["CPUExecutionProvider"])


if __name__ == "__main__":
    main()
