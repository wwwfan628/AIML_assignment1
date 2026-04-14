from lenet5 import LeNet5, LeNet5_Sigmoid
from torch import nn, optim
from torchvision.datasets import MNIST, ImageFolder
import torch
import numpy as np
import argparse
import os
import time
from torchvision import transforms
from loss import SemanticLoss, exactly_one
from torch.utils.data import DataLoader, SubsetRandomSampler


if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Cuda Available")
else:
    device = torch.device("cpu")
    print("No Cuda Available")


def main(args):
    # check whether checkpoints directory exist
    path = os.path.join(os.getcwd(), './checkpoints')
    if not os.path.exists(path):
        os.makedirs(path)

    # set flag & parallel processing
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(1)

    # load dataset
    in_channels, num_classes, dataloader_train, dataloader_test = load_dataset()

    # build neural network
    if args.loss in ['softmax+ce', 'sigmoid+bce','semantic_loss']:
        model = LeNet5(in_channels=in_channels, num_classes=num_classes).to(device)
    elif args.loss == 'sigmoid+ce':
        model = LeNet5_Sigmoid(in_channels=in_channels, num_classes=num_classes).to(device)

    # train
    if args.loss == 'semantic_loss':
        train_semantic_loss(model, dataloader_train, dataloader_test, args)
    else:
        train(model, dataloader_train, dataloader_test, args)


def load_dataset():
    # load dataset
    num_workers = 0
    batch_size = 10
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    data_train = MNIST(root='./datasets', train=True, download=True, transform=transform)
    data_test = MNIST(root='./datasets', train=False, download=True, transform=transform)

    K = 10000  # enter your length here
    subsample_train_indices = torch.randperm(len(data_train))[:K]

    in_channels = data_train[0][0].shape[0]
    num_classes = len(data_train.classes)
    dataloader_train = torch.utils.data.DataLoader(data_train, batch_size=batch_size, sampler=SubsetRandomSampler(subsample_train_indices), pin_memory=True, num_workers=num_workers)
    dataloader_test = torch.utils.data.DataLoader(data_test, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=num_workers)
    return in_channels, num_classes, dataloader_train, dataloader_test


def validate(model, dataloader_test):
    # validate
    total = 0
    correct = 0
    model.eval()
    with torch.no_grad():
        for i, (images, labels) in enumerate(dataloader_test):
            images = images.to(device)
            labels = labels.to(device)
            x = model(images)
            _, pred = torch.max(x, 1)
            pred = pred.cpu()
            total += x.size(0)
            correct += torch.sum(pred == labels)
    return correct*100.0/total



def train(model, dataloader_train, dataloader_test, args):
    dur = []  # duration for training epochs
    if args.loss in ['softmax+ce', 'sigmoid+ce']:
        loss_func = nn.CrossEntropyLoss()
    elif args.loss == 'sigmoid+bce':
        loss_func = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    best_test_acc = 0
    corresp_train_acc = 0
    best_epoch = 0
    cur_step = 0
    for epoch in range(args.max_epoch):
        t0 = time.time()  # start time
        model.train()
        for i, (images, labels) in enumerate(dataloader_train):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            pred = model(images)
            if args.loss == 'sigmoid+bce':
                labels_onehot = torch.nn.functional.one_hot(labels, num_classes=10).float()
                loss = loss_func(pred, labels_onehot)
            else:
                loss = loss_func(pred, labels)
            loss.backward()
            optimizer.step()

        # validate
        dur.append(time.time() - t0)
        train_accuracy = float(validate(model, dataloader_train))
        test_accuracy = float(validate(model, dataloader_test))
        print("Epoch {:05d} | Training Acc {:.4f}% | Test Acc {:.4f}% | Time(s) {:.4f}".format(epoch + 1, train_accuracy, test_accuracy, np.mean(dur)))

        # early stop
        if test_accuracy > best_test_acc:
            best_test_acc = test_accuracy
            corresp_train_acc = train_accuracy
            best_epoch = epoch + 1
            cur_step = 0
            # save checkpoint
            final_param_path = './checkpoints/final_param_lenet5_mnist.pth'
            torch.save(model.state_dict(), final_param_path)
        else:
            cur_step += 1
            if cur_step == args.patience:
                break
    print("Training finished! Best test accuracy = {:.4f}%, corresponding training accuracy = {:.4f}%, "
          "found at Epoch {:05d}.".format(best_test_acc, corresp_train_acc, best_epoch))



def train_semantic_loss(model, dataloader_train, dataloader_test, args):
    dur = []  # duration for training epochs
    manager, exactly_one_formula = exactly_one(10)
    loss_bce = nn.BCEWithLogitsLoss()
    loss_sem = SemanticLoss(exactly_one_formula)
    lambda_sem = args.lambda_sem

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_test_acc = 0
    corresp_train_acc = 0
    best_epoch = 0
    cur_step = 0
    for epoch in range(args.max_epoch):
        t0 = time.time()  # start time
        model.train()
        for i, (images, labels) in enumerate(dataloader_train):
            images = images.to(device)
            labels = labels.to(device)
            labels_onehot = torch.zeros(labels.size(0), 10, device=labels.device)
            labels_onehot.scatter_(1, labels.unsqueeze(1), 1)
            optimizer.zero_grad()
            pred = model(images)
            if torch.isnan(pred).any() or torch.isinf(pred).any():
                print(f"Invalid pred at epoch {epoch + 1}, step {i}")
                break
            bce = loss_bce(pred, labels_onehot)
            sem = loss_sem(pred)
            lambda_sem = args.lambda_sem * min(1.0, (epoch + 1) / 10.0)
            loss = bce + lambda_sem * sem
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Invalid loss at epoch {epoch + 1}, step {i}")
                print(f"bce={bce}, sem={sem}")
                break
            #print(f"bce={bce.item():.4f}, sem={sem.item():.4f}, total={loss.item():.4f}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        optimizer.param_groups[0]['lr'] *= 0.99
        # validate
        dur.append(time.time() - t0)
        train_accuracy = float(validate(model, dataloader_train))
        test_accuracy = float(validate(model, dataloader_test))
        print("Epoch {:05d} | Training Acc {:.4f}% | Test Acc {:.4f}% | Time(s) {:.4f}".format(epoch + 1, train_accuracy, test_accuracy, np.mean(dur)))

        # early stop
        if test_accuracy > best_test_acc:
            best_test_acc = test_accuracy
            corresp_train_acc = train_accuracy
            best_epoch = epoch + 1
            cur_step = 0
            # save checkpoint
            final_param_path = './checkpoints/final_param_lenet5_mnist.pth'
            torch.save(model.state_dict(), final_param_path)
        else:
            cur_step += 1
            if cur_step == args.patience:
                break
    print("Training finished! Best test accuracy = {:.4f}%, corresponding training accuracy = {:.4f}%, "
          "found at Epoch {:05d}.".format(best_test_acc, corresp_train_acc, best_epoch))



if __name__ == '__main__':

    # get parameters
    parser = argparse.ArgumentParser(description="Training LeNet5 on MNIST")
    parser.add_argument('--max_epoch', type=int, default=20, help='max training epoch')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate of optimizer')
    parser.add_argument('--lambda_sem', type=float, default=1e-4, help='weight of semantic loss')
    parser.add_argument('--patience', type=int, default=10, help='patience for early stop')
    parser.add_argument('--loss', type=str, default='softmax+ce', help='loss function combination, choose '
                                                                       'from softmax+ce, sigmoid+ce, sigmoid+bce and semantic_loss')
    args = parser.parse_args()

    print(args)
    main(args)
    print("Finish!")