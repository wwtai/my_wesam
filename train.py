import time

import torch
import copy
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils.utils import ema_update

from datasets.coco_multibox import CocoMultiBoxDataset
from models.sam_wrapper import load_sam_vit_b
from models.inject_lora import inject_lora_into_sam_image_encoder
from trainer.wesam_train_step import train_step_wesam

# 调节version的值实现不同模型结构
# version = 1 复现代码
# version = 2 在复现代码基础上添加置信加权
# version = 3 在复现基础上添加EMA teacher
version = 3


def freeze_all_params(model):
    for p in model.parameters():
        p.requires_grad = False


def enable_lora_only(model):
    for n, p in model.named_parameters():
        p.requires_grad = ("lora" in n.lower())


def collate_one(batch):
    return batch[0]  # batch_size=1


def save_lora_only(model, path: str):
    sd = model.state_dict()
    lora_sd = {k: v.cpu() for k, v in sd.items() if "lora_" in k.lower()}
    torch.save(lora_sd, path)
    print("Saved LoRA weights:", path)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ====== paths ======
    coco_img_dir = r"data/train2017"
    coco_ann = r"data/annotations/instances_train2017.json"
    sam_ckpt = r"sam_vit_b_01ec64.pth"

    # ====== train config ======
    epochs = 50
    max_samples = 5000  # 先小数据跑通
    max_instances = 3
    lr = 2e-4
    grad_clip = 1.0
    r = 8

    # paper-ish weights (你后面再对齐论文)
    lambda_st = 20.0
    lambda_anchor = 0.0
    lambda_contrast = 0.5
    tau = 0.1

    # ====== data ======
    dataset = CocoMultiBoxDataset(
        img_dir=coco_img_dir,
        ann_file=coco_ann,
        max_samples=max_samples,
        max_instances=max_instances,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_one
    )

    # ====== models ======
    sam_anchor = load_sam_vit_b(sam_ckpt, device=device)
    sam_student = load_sam_vit_b(sam_ckpt, device=device)
    sam_teacher = None

    # freeze all
    freeze_all_params(sam_anchor)
    freeze_all_params(sam_student)

    # lora on student image encoder
    inject_lora_into_sam_image_encoder(sam_student, r=r, alpha=1.0)
    sam_student.to(device)  # 把新注入的 LoRA 层也搬到 GPU

    if version == 3:
        sam_teacher = copy.deepcopy(sam_student).eval()
        for p in sam_teacher.parameters():
            p.requires_grad = False

    # enable only lora params
    enable_lora_only(sam_student)

    # optimizer only lora
    params = [p for p in sam_student.parameters() if p.requires_grad]
    # print("[DEBUG] trainable params:", sum(p.numel() for p in params))

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.001)

    # AMP
    scaler = torch.amp.GradScaler("cuda") if device.startswith("cuda") else None

    sam_anchor.eval()
    sam_student.train()

    with open("train_log.txt", "a") as f:
        f.write(
            f"version={version}\n"
        )
    print("version=", version)

    # ====== train ======
    for epoch in range(epochs):

        t0 = time.time()
        sum_loss = 0.0
        sum_st = 0.0
        sum_anc = 0.0
        sum_ctr = 0.0
        sum_wm = 0.0
        sum_wnz = 0.0
        steps = 0

        if epoch < 15:
            lambda_contrast = 0.0
        else:
            lambda_contrast = 0.5

        pbar = tqdm(loader, desc=f"Epoch [{epoch + 1}/{epochs}]", dynamic_ncols=True)
        total_loss = 0.0

        for (image_3hw, masks_nhw, boxes_n4) in pbar:
            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss, logs = train_step_wesam(
                        sam_anchor=sam_anchor,
                        sam_student=sam_student,
                        image_3hw=image_3hw,
                        boxes_n4=boxes_n4,
                        sam_teacher=sam_teacher,
                        lambda_st=lambda_st,
                        lambda_anchor=lambda_anchor,
                        lambda_contrast=lambda_contrast,
                        tau=tau,
                        version=version
                    )
                scaler.scale(loss).backward()
                if grad_clip is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss, logs = train_step_wesam(
                    sam_anchor=sam_anchor,
                    sam_student=sam_student,
                    image_3hw=image_3hw,
                    boxes_n4=boxes_n4,
                    sam_teacher=sam_teacher,
                    lambda_st=lambda_st,
                    lambda_anchor=lambda_anchor,
                    lambda_contrast=lambda_contrast,
                    tau=tau,
                    version=version
                )
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()

            if version == 3:
                ema_update(sam_teacher, sam_student, m=0.996)

            l = float(loss.detach().cpu())
            sum_loss += l
            sum_st += float(logs.get("st", 0.0))
            sum_anc += float(logs.get("anc", 0.0))
            sum_ctr += float(logs.get("ctr", 0.0))
            sum_wm += float(logs.get("w_mean", 0.0))
            sum_wnz += float(logs.get("w_nonzero", 0.0))
            steps += 1

            total_loss += float(loss.detach().cpu())

            if version == 1 or version == 3:
                pbar.set_postfix({
                    "loss": f"{float(loss.detach().cpu()):.4f}",
                    "st": f"{logs['st']:.3f}",
                    "anc": f"{logs['anc']:.3f}",
                    "ctr": f"{logs['ctr']:.3f}",
                    "N": logs["N"],
                })
            elif version == 2:
                pbar.set_postfix({
                    "loss": f"{float(loss.detach().cpu()):.4f}",
                    "st": f"{logs['st']:.3f}",
                    "anc": f"{logs['anc']:.3f}",
                    "ctr": f"{logs['ctr']:.3f}",
                    "N": logs["N"],
                    "w_mean": f"{logs['w_mean']:.3f}",
                    "w_nonzero": f"{logs['w_nonzero']:.3f}"
                })

        if (epoch + 1) % 5 == 0:
            save_lora_only(sam_student, f"wesam_lora_epoch_{epoch + 1}.pth")

        sec = time.time() - t0
        avg_loss = sum_loss / max(1, steps)
        avg_st = sum_st / max(1, steps)
        avg_anc = sum_anc / max(1, steps)
        avg_ctr = sum_ctr / max(1, steps)
        avg_wm = sum_wm / max(1, steps)
        avg_wnz = sum_wnz / max(1, steps)

        with open("train_log.txt", "a") as f:
            f.write(
                f"[{epoch + 1}/{epochs}], "
                f"time={sec:.2f}s, "
                f"avg_loss={avg_loss:.6f}, "
                f"avg_st={avg_st:.6f}, "
                f"avg_anc={avg_anc:.6f}, "
                f"avg_ctr={avg_ctr:.6f}, "
                f"w_mean={avg_wm:.6f}, "
                f"w_nonzero={avg_wnz:.6f}\n"
            )

        print(f"Epoch {epoch + 1} avg loss = {total_loss / len(loader):.4f}")

    # save LoRA only
    save_lora_only(sam_student, "wesam_lora_only.pth")


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
