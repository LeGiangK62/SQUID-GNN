import os
import torch
import matplotlib.pyplot as plt
import pennylane as qml
import argparse
from torch import nn, optim
import numpy as np
from sklearn.metrics import roc_auc_score

from utils import save_checkpoint
from data import load_dataset, eval_dataset
from model import QGNNGraphClassifier_Batched as QGNNGraphClassifier
from test import HandcraftGNN

from datetime import datetime
import time


timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")


result_dir = os.path.join('../results')
os.makedirs(result_dir, exist_ok=True)
os.makedirs(os.path.join(result_dir, 'fig'), exist_ok=True)
os.makedirs(os.path.join(result_dir, 'log'), exist_ok=True)
os.makedirs(os.path.join(result_dir, 'model'), exist_ok=True)
os.makedirs(os.path.join(result_dir, 'train_plot'), exist_ok=True)

param_file = os.path.join(result_dir, 'log', f"{timestamp}_model_parameters.txt")
grad_file = os.path.join(result_dir, 'log', f"{timestamp}_model_gradients.txt")


def get_args():
    parser = argparse.ArgumentParser(description="Train models on OGB molecular datasets (BCE + ROC-AUC)")
    parser.add_argument('--dataset', type=str, default='ogbg-molhiv',
                        choices=['ogbg-molhiv', 'ogbg-molbace', 'ogbg-molbbbp'],
                        help='OGB dataset name')
    parser.add_argument('--train_size', type=int, default=100)
    parser.add_argument('--eval_size', type=int, default=150)
    parser.add_argument('--test_size', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=5e-2)
    parser.add_argument('--step_size', type=int, default=5)
    parser.add_argument('--gamma', type=float, default=0.8)
    parser.add_argument('--node_qubit', type=int, default=3)
    parser.add_argument('--num_gnn_layers', type=int, default=2)
    parser.add_argument('--num_ent_layers', type=int, default=1)
    parser.add_argument('--hidden_channels', type=int, default=32)
    parser.add_argument('--seed', type=int, default=1712)

    # Debug options
    parser.add_argument('--pre_train', type=str, default=None, help='Load the pre-trained model (timestamp as name)')
    parser.add_argument('--continue_train', action='store_true', help='Continue training from pre-trained model')
    parser.add_argument('--plot', action='store_true', help='Enable plotting')
    parser.add_argument('--save_model', action='store_true', help='Enable saving model')
    parser.add_argument('--gradient', action='store_true', help='Enable gradient saving')
    parser.add_argument('--results', action='store_true', help='Evaluate results')
    parser.add_argument('--no_Edge', action='store_true', help='Omit edge attributes')
    parser.add_argument('--count_params', action='store_true', help='Print number of model parameters and exit')

    # For switching between models
    parser.add_argument('--model', type=str, default='qgnn',
                        choices=['qgnn', 'handcraft', 'gin', 'gcn', 'gat', 'sage', 'trans', 'hqgnn'],
                        help="Which model to run")
    parser.add_argument('--graphlet_size', type=int, default=10)

    return parser.parse_args()


# ── Train / Eval (BCE + ROC-AUC) ─────────────────────────────────────────────

def train_graph(model, optimizer, loader, criterion, device, no_edge=False):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        edge_attr = None if no_edge else data.edge_attr
        out = model(data.x, edge_attr, data.edge_index, data.batch)
        loss = criterion(out.squeeze(), data.y.float().squeeze())
        loss.backward()
        optimizer.step()
        total_loss += float(loss) * data.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def test_graph(model, loader, criterion, device, no_edge=False):
    model.eval()
    total_loss = 0
    all_scores = []
    all_labels = []

    for data in loader:
        data = data.to(device)
        edge_attr = None if no_edge else data.edge_attr
        out = model(data.x, edge_attr, data.edge_index, data.batch)
        loss = criterion(out.squeeze(), data.y.float().squeeze())
        total_loss += float(loss) * data.num_graphs

        all_scores.append(torch.sigmoid(out.squeeze()).cpu())
        all_labels.append(data.y.squeeze().cpu())

    avg_loss = total_loss / len(loader.dataset)

    all_scores = torch.cat(all_scores, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()

    try:
        rocauc = roc_auc_score(all_labels, all_scores)
    except ValueError:
        rocauc = 0.0

    return avg_loss, rocauc


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    aux_qubit = 1
    args.node_qubit = args.graphlet_size
    edge_qubit = args.node_qubit - 1
    n_qubits = args.node_qubit + edge_qubit
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_dev = qml.device("default.qubit", wires=n_qubits + aux_qubit)
    print(f'Quantum device: {n_qubits} qubit - {q_dev}')

    # PQC weight shape settings
    w_shapes_dict = {
        'inits': (args.num_ent_layers, 4),
        'strong': (args.num_ent_layers, 4),
        'update': (edge_qubit, args.num_ent_layers, 2 + aux_qubit, 3),
    }

    # Load dataset
    dataset, train_loader, test_loader, task_type = load_dataset(
        name=args.dataset,
        path='../data',
        train_size=args.train_size,
        test_size=args.test_size,
        eval_size=args.eval_size,
        batch_size=args.batch_size
    )

    # Model metadata — all 3 datasets are binary classification with edge attrs
    node_input_dim = dataset[0].x.shape[1] if dataset[0].x is not None else 0
    if args.no_Edge:
        edge_input_dim = 0
    else:
        edge_input_dim = dataset[0].edge_attr.shape[1] if dataset[0].edge_attr is not None else 0
    num_classes = 1  # BCE: single logit output

    # Model init
    if args.model == 'qgnn':
        model = QGNNGraphClassifier(
            q_dev=q_dev,
            w_shapes=w_shapes_dict,
            hidden_dim=args.hidden_channels,
            node_input_dim=node_input_dim,
            edge_input_dim=edge_input_dim,
            graphlet_size=args.node_qubit,
            hop_neighbor=args.num_gnn_layers,
            num_classes=num_classes,
            one_hot=0
        )
    elif args.model == 'hqgnn':
        from baseline import HQGNN_Graph
        model = HQGNN_Graph(
            in_channels=node_input_dim,
            hidden_channels=args.hidden_channels,
            out_channels=num_classes,
            num_layers=args.num_gnn_layers,
        )
    elif args.model == 'handcraft':
        model = HandcraftGNN(
            q_dev=q_dev,
            w_shapes=w_shapes_dict,
            node_input_dim=node_input_dim,
            edge_input_dim=edge_input_dim,
            graphlet_size=args.graphlet_size,
            hop_neighbor=args.num_gnn_layers,
            num_classes=num_classes,
            one_hot=0
        )
    elif args.model == 'gin':
        from baseline import GIN_Graph
        model = GIN_Graph(
            in_channels=node_input_dim,
            hidden_channels=args.hidden_channels,
            out_channels=num_classes,
            num_layers=args.num_gnn_layers,
        )
    elif args.model == 'gcn':
        from baseline import GCN_Graph
        model = GCN_Graph(
            in_channels=node_input_dim,
            hidden_channels=args.hidden_channels,
            out_channels=num_classes,
            num_layers=args.num_gnn_layers,
        )
    elif args.model == 'gat':
        from baseline import GAT_Graph
        model = GAT_Graph(
            in_channels=node_input_dim,
            hidden_channels=args.hidden_channels // 8,
            out_channels=num_classes,
            num_layers=args.num_gnn_layers,
            heads=8,
        )
    elif args.model == 'sage':
        from baseline import GraphSAGE_Graph
        model = GraphSAGE_Graph(
            in_channels=node_input_dim,
            hidden_channels=args.hidden_channels,
            out_channels=num_classes,
            num_layers=args.num_gnn_layers,
        )
    elif args.model == 'trans':
        from baseline import Transformer_Graph
        model = Transformer_Graph(
            in_channels=node_input_dim,
            hidden_channels=args.hidden_channels // 8,
            out_channels=num_classes,
            num_layers=args.num_gnn_layers,
            heads=8,
        )
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    model = model.to(device)

    if args.count_params:
        quantum_params = 0
        classical_params = 0
        for module in model.modules():
            if isinstance(module, qml.qnn.TorchLayer):
                quantum_params += sum(p.numel() for p in module.parameters())
            elif list(module.children()) == []:
                classical_params += sum(p.numel() for p in module.parameters())
        total = quantum_params + classical_params
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model: {args.model}")
        print(f"Total parameters:     {total}")
        print(f"  Quantum parameters: {quantum_params}")
        print(f"  Classical parameters: {classical_params}")
        print(f"Trainable parameters: {trainable}")
        return

    # All 3 datasets: BCE loss + ROC-AUC metric
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    result_base = f"{timestamp}_{args.model}_{args.graphlet_size}_{args.epochs}_{args.lr}"
    plot_train_path = os.path.join(result_dir, 'fig', f"{args.dataset.lower()}_plot_{result_base}_train.png")
    npz_path = os.path.join(result_dir, 'train_plot', f"{args.dataset.lower()}_data_{result_base}.npz")
    model_save = os.path.join(result_dir, 'model', f"{args.dataset.lower()}_model_{result_base}.pt")

    train_losses = []
    test_losses = []
    train_aucs = []
    test_aucs = []

    # Training loop
    if args.gradient:
        string = "="*10 + f"{timestamp}_{args.model}_{args.graphlet_size}_{args.dataset.lower()}_{args.epochs}epochs_lr{args.lr}_{args.gamma}over{args.step_size}" + "="*10
        with open(param_file, "w") as f_param:
            f_param.write(string + "\n")
        with open(grad_file, "w") as f_grad:
            f_grad.write(string + "\n")

    start = time.time()
    step_plot = args.epochs // 10 if args.epochs > 10 else 1

    print(f"\n ===={timestamp}==== ")

    if args.pre_train is not None:
        pre_trained_path = os.path.join(result_dir, 'model', f"{args.dataset.lower()}_model_{args.pre_train}.pt")
        checkpoint = torch.load(pre_trained_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])

        pre_train_npz_path = os.path.join(result_dir, 'train_plot', f"{args.dataset.lower()}_data_{args.pre_train}.npz")
        pre_train_data = np.load(pre_train_npz_path)
        pre_train_epoch = pre_train_data['epoch'].shape[0]
        train_losses = pre_train_data['train_losses'].tolist()
        test_losses = pre_train_data['test_losses'].tolist()
        train_aucs = pre_train_data['train_aucs'].tolist()
        test_aucs = pre_train_data['test_aucs'].tolist()
        print(f"Pre-trained model loaded from {pre_trained_path} with {pre_train_epoch} epochs.")
        if not args.continue_train:
            model.eval()
            print("Skip training...")
        else:
            print(f"Continuing training model {args.model} with {args.graphlet_size} graphlet size with {args.epochs} epochs, "
                  f"learning rate {args.lr}, step size {args.step_size}, and gamma {args.gamma}.")
    else:
        print(f"Training model {args.model} on {args.dataset} (BCE + ROC-AUC) with {args.graphlet_size} graphlet size with {args.epochs} epochs, "
              f"learning rate {args.lr}, step size {args.step_size}, and gamma {args.gamma}.")

    if args.continue_train or args.pre_train is None:
        for epoch in range(args.epochs):
            train_graph(model, optimizer, train_loader, criterion, device, args.no_Edge)
            train_loss, train_auc = test_graph(model, train_loader, criterion, device, args.no_Edge)
            test_loss, test_auc = test_graph(model, test_loader, criterion, device, args.no_Edge)
            scheduler.step()
            if args.save_model:
                save_checkpoint(model, optimizer, model_save)
            train_losses.append(train_loss)
            test_losses.append(test_loss)
            train_aucs.append(train_auc)
            test_aucs.append(test_auc)
            np.savez_compressed(
                npz_path,
                epoch=np.arange(1, epoch + 2),
                train_losses=np.array(train_losses),
                test_losses=np.array(test_losses),
                train_aucs=np.array(train_aucs),
                test_aucs=np.array(test_aucs),
            )
            ############
            if args.gradient:
                with open(param_file, "a") as f_param:
                    f_param.write("="*40 + f" Epoch {epoch} " + "="*40 + "\n")
                    for name, param in model.named_parameters():
                        f_param.write(f"{name}:\n{param.data.cpu().numpy()}\n\n")

                with open(grad_file, "a") as f_grad:
                    f_grad.write("="*40 + f" Epoch {epoch} " + "="*40 + "\n")
                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            if param.grad is None:
                                f_grad.write(f"{name}: No gradient (None)\n")
                            else:
                                grad = param.grad.cpu().numpy()
                                f_grad.write(f"{name}:\n{grad}\n\n")
            ############
            if epoch % step_plot == 0:
                print(f"Epoch {epoch+1:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f}, ROC-AUC: {train_auc:.4f} | "
                      f"Test Loss: {test_loss:.4f}, ROC-AUC: {test_auc:.4f}")

    if args.save_model:
        print(f"Model checkpoint saved to {model_save}")
    end = time.time()
    print(f"Total execution time: {end - start:.6f} seconds")
    if test_aucs:
        print(f"Best test ROC-AUC: {max(test_aucs):.4f}")

    if args.plot:
        if args.pre_train is None:
            pre_train_epoch = 0
        total_epoch = args.epochs + pre_train_epoch
        epochs_range = range(1, total_epoch + 1)

        plt.figure(figsize=(10, 5))
        plt.suptitle(f"{args.model.upper()} on {args.dataset.upper()} (BCE + ROC-AUC)", fontsize=14)
        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, train_losses, label="Train Loss")
        plt.plot(epochs_range, test_losses, label="Test Loss")
        plt.title("Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, train_aucs, label="Train ROC-AUC")
        plt.plot(epochs_range, test_aucs, label="Test ROC-AUC")
        plt.title("ROC-AUC")
        plt.xlabel("Epoch")
        plt.ylabel("ROC-AUC")
        plt.legend()

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(plot_train_path, dpi=300)

    if args.results:
        aucs = []
        num_runs = 100
        for each in range(num_runs):
            eval_loader, _ = eval_dataset(
                name=args.dataset,
                path='../data',
                eval_size=args.eval_size,
                batch_size=args.batch_size,
                seed=args.seed + each
            )
            _, eval_auc = test_graph(model, eval_loader, criterion, device, args.no_Edge)
            aucs.append(eval_auc)

        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs, ddof=1)
        print(f"{args.model} Mean ROC-AUC: {mean_auc:.4f} +/- {std_auc:.3f}")


if __name__ == "__main__":
    args = get_args()
    main(args)
