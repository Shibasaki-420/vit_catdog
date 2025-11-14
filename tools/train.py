import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
import numpy as np

from nets.vit import ViT
from utils.callbacks import LossHistory
from utils.dataloader import DataGenerator, detection_collate
from utils.utils import get_classes, init_weights
from utils.utils_fit import execute_one_epoch


def train(opt):
    classes_path = 'config/catdog.txt'
    class_names, num_classes = get_classes(classes_path)

    # 调用按照超参装配好的vit
    pretrained = False
    if opt.model == 'vit':
        model = ViT(num_classes=num_classes, pretrained=pretrained)
    if not pretrained:
        init_weights(model)



    # 加载预训练，但改掉分类头
    if opt.weight != '':
        print(f"Loading pretrained weights from {opt.weight} ...")
        device = torch.device('cuda' if (getattr(opt, 'cuda', False) and torch.cuda.is_available()) else 'cpu')

        ckpt = torch.load(opt.weight, map_location=device)
        if isinstance(ckpt, dict) and any(k in ckpt for k in ['state_dict', 'model']):
            ckpt = ckpt.get('state_dict', ckpt.get('model', ckpt))

        # 去掉 DataParallel 的 'module.' 前缀
        ckpt = {k.replace('module.', ''): v for k, v in ckpt.items()}

        def reset_classifier(m, num_classes):
            if hasattr(m, 'head') and isinstance(m.head, torch.nn.Linear):
                m.head = torch.nn.Linear(m.head.in_features, num_classes)
            elif hasattr(m, 'fc') and isinstance(m.fc, torch.nn.Linear):
                m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
            elif hasattr(m, 'classifier') and isinstance(m.classifier, torch.nn.Linear):
                m.classifier = torch.nn.Linear(m.classifier.in_features, num_classes)

        reset_classifier(model, num_classes)

        model_state = model.state_dict()

        # 过滤：只保留名字存在且shape一致的参数（自动跳过分类头等不匹配层）
        filtered = {}
        skipped = []
        for k, v in ckpt.items():
            if k in model_state and v.shape == model_state[k].shape:
                filtered[k] = v
            else:
                skipped.append(k)

        missing, unexpected = model.load_state_dict(filtered, strict=False)

        print(f"✅ Loaded params: {len(filtered)} | 🧩 Skipped (shape/name mismatch): {len(skipped)}")
        if missing:
            print("Missing keys (in model but not in ckpt):", missing)
        if unexpected:
            print("Unexpected keys (in ckpt but not in model):", unexpected)


    # =========================
    # 读取训练 / 验证标注
    # =========================
    model_train = model.train()
    if opt.cuda:
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    loss_history = LossHistory("logs/")

    with open(opt.annotation_path, "r") as f:
        train_lines_all = f.readlines()

    use_external_val = hasattr(opt, "val_annotation_path") and opt.val_annotation_path and os.path.exists(opt.val_annotation_path)  # NEW

    if use_external_val:
        with open(opt.val_annotation_path, "r") as f:
            val_lines_all = f.readlines()
        np.random.seed(10101)
        np.random.shuffle(train_lines_all)
        np.random.seed(None)

        num_train = len(train_lines_all)
        num_val   = len(val_lines_all)
        train_lines = train_lines_all
        val_lines   = val_lines_all
        print(f"[INFO] Using external validation set: {opt.val_annotation_path}  (train={num_train}, val={num_val})")  # NEW
    else:
        lines = train_lines_all[:]
        np.random.seed(10101)
        np.random.shuffle(lines)
        np.random.seed(None)

        val_split = 0.1
        num_val   = int(len(lines) * val_split)
        num_train = len(lines) - num_val
        train_lines = lines[:num_train]
        val_lines   = lines[num_train:]
        print(f"[INFO] Split validation from training: val_split={val_split} (train={num_train}, val={num_val})")  # NEW

    # =============== 冻结阶段 ===============
    if True:
        lr = opt.lr
        Init_Epoch = opt.Init_Epoch
        Freeze_Epoch = opt.Freeze_Epoch

        epoch_step     = num_train // opt.batch_size
        epoch_step_val = num_val   // opt.batch_size


        optimizer = optim.Adam(model_train.parameters(), lr, weight_decay=5e-4)
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.94)

        train_dataset = DataGenerator(train_lines, opt.input_shape, True)   
        val_dataset   = DataGenerator(val_lines,   opt.input_shape, False)  

        gen     = DataLoader(train_dataset, batch_size=opt.batch_size, num_workers=opt.num_workers, pin_memory=True,
                             drop_last=True, collate_fn=detection_collate)
        gen_val = DataLoader(val_dataset,   batch_size=opt.batch_size, num_workers=opt.num_workers, pin_memory=True,
                             drop_last=True, collate_fn=detection_collate)

        if opt.Freeze_Train:
            model.freeze_backbone()

        # 按照流程推进一个epoch，同时做好log和plot
        for epoch in range(Init_Epoch, Freeze_Epoch):
            execute_one_epoch(model_train, model, loss_history, optimizer, epoch, epoch_step, epoch_step_val,
                          gen, gen_val, Freeze_Epoch, opt.cuda)
            lr_scheduler.step()

    # =============== 解冻阶段 ===============
    if True:
        lr = opt.UnFreeze_lr
        Batch_size = opt.batch_size
        Freeze_Epoch = opt.Freeze_Epoch
        Epoch = opt.Epochs

        epoch_step     = num_train // Batch_size
        epoch_step_val = num_val   // Batch_size


        optimizer = optim.Adam(model_train.parameters(), lr, weight_decay=5e-4)
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.94)

        train_dataset = DataGenerator(train_lines, opt.input_shape, True)   
        val_dataset   = DataGenerator(val_lines,   opt.input_shape, False)

        gen     = DataLoader(train_dataset, batch_size=Batch_size, num_workers=opt.num_workers, pin_memory=True,
                             drop_last=True, collate_fn=detection_collate)
        gen_val = DataLoader(val_dataset,   batch_size=Batch_size, num_workers=opt.num_workers, pin_memory=True,
                             drop_last=True, collate_fn=detection_collate)

        if opt.Freeze_Train:
            model.Unfreeze_backbone()

        # 按照流程推进一个epoch，同时做好log和plot
        for epoch in range(Freeze_Epoch, Epoch):
            execute_one_epoch(model_train, model, loss_history, optimizer, epoch, epoch_step, epoch_step_val,
                          gen, gen_val, Epoch, opt.cuda)
            lr_scheduler.step()
