"""Replace internal family names such as `cnn-output-shape` in a finished lesson with readable labels. Usage: python3 scripts/label_families.py TOPIC..."""
import json, re, sys
UP = {
    "1d": "1D", "2d": "2D", "3d": "3D", "rgb": "RGB",
    "cnn": "CNN", "cnns": "CNNs", "mlp": "MLP", "macs": "MACs",
    "rnn": "RNN", "rnns": "RNNs", "lstm": "LSTM", "gru": "GRU", "bptt": "BPTT",
    "vit": "ViT", "qkv": "QKV", "pca": "PCA", "relu": "ReLU", "bn": "BatchNorm",
    "sift": "SIFT", "surf": "SURF", "log": "LoG", "dog": "DoG", "mser": "MSER",
    "ransac": "RANSAC", "bow": "BoW", "vlad": "VLAD", "lrn": "LRN",
    "resnet": "ResNet", "alexnet": "AlexNet", "vgg": "VGG", "mobilenet": "MobileNet",
    "efficientnet": "EfficientNet", "densenet": "DenseNet", "googlenet": "GoogLeNet",
    "cam": "CAM", "gradcam": "Grad-CAM", "segnet": "SegNet", "sam": "SAM",
    "rcnn": "R-CNN", "rpn": "RPN", "roi": "RoI", "fpn": "FPN", "yolo": "YOLO",
    "ssd": "SSD", "retinanet": "RetinaNet", "detr": "DETR",
    "iou": "IoU", "nms": "NMS", "map": "mAP", "ap": "AP",
    "gan": "GAN", "gans": "GANs", "vae": "VAE", "vaes": "VAEs", "vqvae": "VQ-VAE",
    "stylegan": "StyleGAN", "progan": "ProgressiveGAN", "ddpm": "DDPM", "cfg": "CFG",
    "kl": "KL", "mle": "MLE", "mig": "MIG", "fid": "FID",
    "simclr": "SimCLR", "moco": "MoCo", "infonce": "InfoNCE",
    "clip": "CLIP", "blip": "BLIP", "vlm": "VLM", "vqa": "VQA", "bleu": "BLEU",
    "fgsm": "FGSM", "pgd": "PGD", "cv": "CV", "l1": "L1", "l2": "L2",
    "adam": "Adam", "sgd": "SGD", "cnnarch": "CNN architecture",
}
F = {q["fam"] for q in json.load(open("data/bank.json"))["questions"]}
def nice(m):
    if m[1] not in F: return m[0]
    s = " ".join(UP.get(w, w) for w in m[1].split("-")); return s[0].upper() + s[1:]
for t in sys.argv[1:]:
    p = f"content/learn/{t}.md"; s = open(p).read(); n = re.sub(r"`([a-z0-9-]+)`", nice, s); open(p, "w").write(n); print(t, "changed" if n != s else "same")
    s = open(p).read(); n = re.sub(r"\| (\d+) to \1 \|", r"| \1 |", s); open(p, "w").write(n)  # "2 to 2" marks reads oddly
