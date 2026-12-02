import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MLP, HeteroConv, GraphConv, GINConv, GCNConv, GATConv, SAGEConv, TransformerConv, global_add_pool, global_mean_pool
import pennylane as qml


class GIN_Node(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            mlp = MLP(in_channels if i==0 else hidden_channels,
                       hidden_channels, hidden_channels)
            self.convs.append(GINConv(nn=mlp, train_eps=False))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        x = self.dropout(x)
        return self.classifier(x)
    

class GAT_Node(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers, heads=8, dropout=0.6):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i==0 else hidden_channels * heads
            if i < num_layers-1:
                self.convs.append(
                    GATConv(in_ch, hidden_channels, heads=heads, dropout=dropout)
                )
            else:
                # final layer: single head, no concat
                self.convs.append(
                    GATConv(in_ch, out_channels, heads=1, concat=False, dropout=dropout)
                )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_attr, edge_index, batch=None):
        x = self.dropout(x)
        for conv in self.convs[:-1]:
            x = F.elu(conv(x, edge_index))
        x = self.dropout(x)
        return self.convs[-1](x, edge_index)
    
# class GraphSAGE_Node(torch.nn.Module):
#     def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout=0.5):
#         super().__init__()
#         self.convs = torch.nn.ModuleList()
#         # tầng đầu
#         self.convs.append(SAGEConv(in_channels, hidden_channels))
#         # các tầng ẩn
#         for _ in range(num_layers - 2):
#             self.convs.append(SAGEConv(hidden_channels, hidden_channels))
#         # tầng đầu ra
#         self.convs.append(SAGEConv(hidden_channels, out_channels))
#         self.dropout = dropout

#     def forward(self, x, edge_attr,edge_index, batch=None):
#         for i, conv in enumerate(self.convs):
#             x = conv(x, edge_index)
#             if i != len(self.convs) - 1:
#                 x = F.relu(x)
#                 x = F.dropout(x, p=self.dropout, training=self.training)
#         return x

class Transformer_Node(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads=1):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels * heads
            self.convs.append(TransformerConv(in_dim, hidden_channels, heads=heads))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_channels * heads, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = self.dropout(x)
        return self.classifier(x)
    
class GraphSAGE_Node(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        for i in range(num_layers):
            in_ch  = in_channels if i==0 else hidden_channels
            out_ch = hidden_channels #out_channels  if i==num_layers-1 else hidden_channels
            self.convs.append(SAGEConv(in_ch, out_ch))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = conv(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        return self.classifier(x)
    
## NOTE: Graph Task
# class MLP(nn.Module):
#     def __init__(self, in_dim, hidden_dim, num_layers):
#         super().__init__()
#         layers = []
#         # input layer
#         layers.append(nn.Linear(in_dim, hidden_dim))
#         layers.append(nn.ReLU())
#         layers.append(nn.BatchNorm1d(hidden_dim))
#         # hidden layers
#         for _ in range(num_layers - 1):
#             layers.append(nn.Linear(hidden_dim, hidden_dim))
#             layers.append(nn.ReLU())
#             layers.append(nn.BatchNorm1d(hidden_dim))
#         self.net = nn.Sequential(*layers)

#     def forward(self, x):
#         return self.net(x)

class GIN_Graph(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout=None):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            # mlp = MLP(in_dim,
            #            hidden_channels, hidden_channels)
            mlp = MLP([in_channels if i==0 else hidden_channels,
                       hidden_channels, hidden_channels])
            self.convs.append(GINConv(nn=mlp, train_eps=False))
        self.dropout = nn.Dropout(0.5 if dropout is None else dropout)   # None = this model's default
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = conv(x, edge_index)
        x = global_add_pool(x, batch)
        x = F.relu(self.lin1(x))
        x = self.dropout(x)
        out = self.classifier(x)
        if getattr(self, 'raw_output', False):   # regression (main_bench.py): no log_softmax
            return out
        return F.log_softmax(out, dim=-1)
    
class GCN_Graph(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout=None):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            self.convs.append(GCNConv(in_dim,hidden_channels))
        # self.conv1 = GCNConv(18, 64, 6)
        self.dropout = nn.Dropout(0.2 if dropout is None else dropout)   # None = this model's default
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = self.dropout(x)
        x = global_add_pool(x, batch)
        x = self.classifier(x)
        if getattr(self, 'raw_output', False):   # regression (main_bench.py): no log_softmax
            return x
        return F.log_softmax(x, dim = 1)
    
class GAT_Graph(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads=1, dropout=None):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels * heads
            self.convs.append(GATConv(in_dim, hidden_channels, heads=heads))
        self.dropout = nn.Dropout(0.1 if dropout is None else dropout)   # None = this model's default
        self.classifier = nn.Linear(hidden_channels * heads, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = self.dropout(x)
        x = global_mean_pool(x, batch)#global_add_pool(x, batch)
        return self.classifier(x)


class GraphSAGE_Graph(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout=None):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            self.convs.append(SAGEConv(in_dim, hidden_channels))
        self.dropout = nn.Dropout(0.1 if dropout is None else dropout)   # None = this model's default
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = self.dropout(x)
        x = global_add_pool(x, batch)
        return self.classifier(x)
    
    
class Transformer_Graph(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads=1, dropout=None):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels * heads
            self.convs.append(TransformerConv(in_dim, hidden_channels, heads=heads))
        self.dropout = nn.Dropout(0.1 if dropout is None else dropout)   # None = this model's default
        self.classifier = nn.Linear(hidden_channels * heads, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = self.dropout(x)
        x = global_add_pool(x, batch)
        return self.classifier(x)
    
    
##
class GIN_MUTAG(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            # mlp = MLP(in_dim,
            #            hidden_channels, hidden_channels)
            mlp = MLP([in_channels if i==0 else hidden_channels,
                       hidden_channels, hidden_channels])
            self.convs.append(GINConv(nn=mlp, train_eps=False))
        self.dropout = nn.Dropout(0.5)
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = conv(x, edge_index)
        x = global_add_pool(x, batch)
        x = F.relu(self.lin1(x))
        x = self.dropout(x)
        return F.log_softmax(self.classifier(x), dim=-1)
    
##
class GCN_Node(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch  = in_channels if i==0 else hidden_channels
            out_ch = hidden_channels #out_channels  if i==num_layers-1 else hidden_channels
            self.convs.append(GCNConv(in_ch, out_ch))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        # for conv in self.convs[:-1]:
        for conv in self.convs:
            x = conv(x, edge_index)
        x = F.sigmoid(x)
        x = self.dropout(x)
        # last layer, no activation
        return self.classifier(x)

class GNN_Node(nn.Module):
    def __init__(self, name, in_channels, hidden_channels, out_channels, num_layers, heads=1):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            if name == 'gin':
                mlp = MLP([in_channels if i==0 else hidden_channels,
                        hidden_channels, hidden_channels])
                self.convs.append(GINConv(nn=mlp, train_eps=False))
            elif name == 'gcn':
                in_ch  = in_channels if i==0 else hidden_channels
                out_ch = hidden_channels #out_channels  if i==num_layers-1 else hidden_channels
                self.convs.append(GCNConv(in_ch, out_ch))
            elif name == 'sage':
                in_ch  = in_channels if i==0 else hidden_channels
                out_ch = hidden_channels #out_channels  if i==num_layers-1 else hidden_channels
                self.convs.append(SAGEConv(in_ch, out_ch))
            elif name == 'trans':
                in_dim = in_channels if i == 0 else hidden_channels
                self.convs.append(TransformerConv(in_dim, hidden_channels//heads, heads=heads))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))     # non-linearity after every layer, not only the last one
        x = self.dropout(x)
        return self.classifier(x)

# Heterogeneous Graph

class HeteroGNN_Node(nn.Module):
    def __init__(self, name, node_name, metadata, in_channels, hidden_channels, out_channels, num_layers, heads=1):
        super().__init__()
        self.name = name
        self.num_layers = num_layers
        self.convs = nn.ModuleList()

        for i in range(num_layers):
            layer = HeteroConv(
                {
                    edge_type: self.build_conv(
                        name=name,
                        in_channels=in_channels if i == 0 else hidden_channels,
                        out_channels=hidden_channels//(heads if name == 'trans' else 1),
                        heads=heads
                    )
                    for edge_type in metadata[1]  # edge_types
                },
                aggr='sum'
            )
            self.convs.append(layer)

        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def build_conv(self, name, in_channels, out_channels, heads=1):
        if name == 'gin':
            mlp = MLP([in_channels, out_channels, out_channels])
            return GINConv(nn=mlp, train_eps=False)
        elif name == 'gcn':
            return GraphConv(in_channels, out_channels)
        elif name == 'sage':
            return SAGEConv(in_channels, out_channels)
        elif name == 'trans':
            return TransformerConv(in_channels, out_channels, heads=heads)
        else:
            raise ValueError(f"Unknown conv name: {name}")

    def forward(self, x_dict, edge_attr_dict, edge_index_dict):
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict = {k: self.dropout(v) for k, v in x_dict.items()}
        return self.classifier(x_dict['movie']) 
    
class QuantumMLP_Amplitude(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, n_q_layers=1):
        super().__init__()
        self.n_qubits = 3
        self.to32 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2**self.n_qubits),
        )
        self.n_q_layers = n_q_layers

        dev = qml.device("default.qubit", wires=self.n_qubits)
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            # inputs: (32,)
            qml.AmplitudeEmbedding(inputs, wires=range(self.n_qubits), normalize=True)

            for l in range(self.n_q_layers):
                for i in range(self.n_qubits):
                    qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            return qml.probs(wires=range(self.n_qubits))

        weight_shapes = {"weights": (self.n_q_layers, self.n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

        self.post = nn.Sequential(
            nn.Linear(2**self.n_qubits, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        amps = self.to32(x)         
        amps = torch.tanh(amps)

        # one batched circuit call (PennyLane broadcasting) instead of one call per node: same outputs, ~100x faster
        q_out = self.qlayer(amps)
        return self.post(q_out)

class HQGNN_Graph(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 n_q_layers=1):
        super().__init__()
        self.convs = nn.ModuleList()

        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            qnn = QuantumMLP_Amplitude(
                in_dim=in_dim,
                hidden_dim=hidden_channels,
                out_dim=hidden_channels,
                n_q_layers=n_q_layers
            )
            self.convs.append(GINConv(nn=qnn, train_eps=False))

        self.dropout = nn.Dropout(0.1)
        self.lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs:
            x = conv(x, edge_index)

        x = global_add_pool(x, batch)
        x = F.relu(self.lin1(x))
        x = self.dropout(x)
        out = self.classifier(x)
        if getattr(self, 'raw_output', False):   # regression (main_bench.py): no log_softmax
            return out
        return F.log_softmax(out, dim=-1)
    

class QuantumMLP_Amp32(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, n_q_layers=1):
        super().__init__()
        self.to32 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 32),
        )

        self.n_qubits = 5
        self.n_q_layers = n_q_layers
        dev = qml.device("default.qubit", wires=self.n_qubits)

        # TorchLayer yêu cầu tham số dữ liệu tên "inputs"
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AmplitudeEmbedding(inputs, wires=range(self.n_qubits), normalize=True)

            for l in range(self.n_q_layers):
                for i in range(self.n_qubits):
                    qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])

            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        weight_shapes = {"weights": (self.n_q_layers, self.n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

        self.post = nn.Sequential(
            nn.Linear(self.n_qubits, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        amps = self.to32(x)            
        amps = torch.tanh(amps)
        # one batched circuit call (PennyLane broadcasting) instead of one call per node: same outputs, ~100x faster
        q_out = self.qlayer(amps)
        return self.post(q_out)


class HQGNN_Node(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 n_q_layers=1, dropout_p=0.1, act="relu"):
        super().__init__()
        self.convs = nn.ModuleList()
        self.dropout = nn.Dropout(dropout_p)
        self.act = act

        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            out_dim = out_channels if i == num_layers - 1 else hidden_channels

            qnn = QuantumMLP_Amp32(
                in_dim=in_dim,
                hidden_dim=hidden_channels,
                out_dim=out_dim,
                n_q_layers=n_q_layers
            )
            self.convs.append(GINConv(nn=qnn, train_eps=False))

    def forward(self, x, edge_attr, edge_index, batch=None):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)

            if self.act == "sigmoid":
                x = torch.sigmoid(x)
            else:
                x = F.relu(x)

            x = self.dropout(x)
        x = self.convs[-1](x, edge_index)
        return x