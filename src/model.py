import torch
import torch.nn as nn
import pennylane as qml
from pennylane import numpy as np
import torch.nn.functional as F
from torch_geometric.nn import MLP, global_add_pool, global_mean_pool, global_max_pool   

from utils import star_subgraph

## Todo: New Approach, Message and Aggregate Seperate

def message_passing_pqc(strong, twodesign, inits, wires):
    edge, center, neighbor = wires
    qml.CRX(inits[0, 0], wires=[neighbor, edge])
    qml.CRY(inits[0, 1], wires=[edge, neighbor])
    qml.StronglyEntanglingLayers(weights=strong[0], wires=[edge, neighbor])
    

def entangle_circuit(strong, inits, wires):
    w0,_, w1 = wires
    ## 14
    num_ent_layer = strong.shape[0]
    
    for i in range(num_ent_layer):
        qml.RY(inits[i,1], wires=w0)
        qml.RY(inits[i,2], wires=w1)
        
        qml.CRX(strong[i,0], wires=[w0,w1])
        qml.CRX(strong[i,1], wires=[w1,w0])
        
        qml.RY(inits[i,2], wires=w0)
        qml.RY(inits[i,3], wires=w1)
        
        qml.CRX(strong[i,2], wires=[w0,w1])
        qml.CRX(strong[i,3], wires=[w1,w0])
    ##
    

def qgcn_enhance_layer(inputs, spreadlayer, strong, inits, update):
    edge_feat_dim = feat_dim = node_feat_dim = 2
    inputs = inputs.reshape(-1,feat_dim)
    
    # The number of avaible nodes and edges
    total_shape = inputs.shape[0]
    num_nodes = (total_shape+1)//2
    num_edges = num_nodes - 1
    
    adjacency_matrix, vertex_features = inputs[:num_edges,:], inputs[num_edges:,:]

    # The number of qubits assiged to each node and edge
    num_qbit = spreadlayer.shape[1]
    num_nodes_qbit = (num_qbit+1)//2
    num_edges_qbit = num_nodes_qbit - 1
    
    center_wire = num_edges_qbit
    
    # Encoding
    for i in range(num_edges):
        qml.RY(adjacency_matrix[i][0], wires=i)
        qml.RZ(adjacency_matrix[i][1], wires=i)
        # qml.RX(adjacency_matrix[i][2], wires=i)
    
    for i in range(num_nodes):
        qml.RY(vertex_features[i][0], wires=center_wire+i)
        qml.RZ(vertex_features[i][1], wires=center_wire+i)
        # qml.RX(vertex_features[i][2], wires=center_wire+i)
    
    # MSG - input center but do not use 
    for i in range(num_edges):

        # message_passing_pqc(strong=strong, twodesign=twodesign, inits=inits, 
        #                     wires=[i, center_wire, center_wire+i+1])
        entangle_circuit(strong=strong, inits=inits, 
                            wires=[i, center_wire, center_wire+i+1])

    # AGG - need update
    # for i in range(num_edges):
    #     # qml.StronglyEntanglingLayers(weights=update[0], wires=[center_wire, center_wire+i+1])
    for i in range(num_edges):
        # # No auxiliary
        # qml.StronglyEntanglingLayers(weights=update[i],wires=[center_wire, center_wire+i+1])
        # 2 qubit auxiliary
        qml.StronglyEntanglingLayers(weights=update[i],wires=[center_wire, center_wire+i+1, num_qbit, num_qbit+1])

    # Measurement - do not touch    
    expval = [
        qml.expval(qml.PauliZ(center_wire)),
        qml.expval(qml.PauliZ(num_qbit)),
        qml.expval(qml.PauliZ(num_qbit+1)),
    ]
    return expval


def qgcn_enhance_layer_batched(inputs, strong, inits, update):
    """
    inputs:
      - shape [flat_dim] cho 1 sample
      - hoặc [B, flat_dim] cho batch

    Với graphlet cố định:
      num_edges = update.shape[0]
      num_nodes = num_edges + 1

    Mỗi sample được tổ chức thành:
      [edge_0 ... edge_{K-1}, center, neigh_0 ... neigh_{K-1}]
    với feat_dim = 2
    """
    feat_dim = 2
    num_edges = update.shape[0]
    num_nodes = num_edges + 1
    rows_per_sample = 2 * num_edges + 1  # edges + center + neighbors

    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)   # [1, flat_dim]

    batch_size = inputs.shape[0]
    inputs = inputs.reshape(batch_size, rows_per_sample, feat_dim)

    edge_start = 0
    node_start = num_edges
    aux_start = num_edges + num_nodes
    center_wire = node_start

    # 1) Encode edge features
    for i in range(num_edges):
        qml.RY(inputs[:, i, 0], wires=edge_start + i)
        qml.RZ(inputs[:, i, 1], wires=edge_start + i)

    # 2) Encode node features
    for i in range(num_nodes):
        qml.RY(inputs[:, num_edges + i, 0], wires=node_start + i)
        qml.RZ(inputs[:, num_edges + i, 1], wires=node_start + i)

    # 3) Entanglement
    for i in range(num_edges):
        neighbor_w = node_start + i + 1
        edge_w = edge_start + i
        entangle_circuit(
            strong=strong,
            inits=inits,
            wires=[edge_w, center_wire, neighbor_w]
        )

    # 4) Update
    for i in range(num_edges):
        neighbor_w = node_start + i + 1
        u_wires = [center_wire, neighbor_w, aux_start]
        qml.StronglyEntanglingLayers(weights=update[i], wires=u_wires)

    # 5) Readout
    return [
        qml.expval(qml.PauliZ(center_wire)),
        qml.expval(qml.PauliX(center_wire)),
        qml.expval(qml.PauliZ(aux_start)),
        qml.expval(qml.PauliX(aux_start)),
        # qml.expval(qml.PauliZ(aux_start + 1)),
    ]


def aggregate_circuit(w_pre, agg, w_post, center_wire, neighbor_wires):
    """
    AGG block (new): W_pre(center) -> [Rot(neighbor) -> CNOT(center -> neighbor)] * K -> W_post(center)

    `agg` is shared by every neighbor. All CNOTs share the same control, so they
    commute and the block is invariant to the neighbor order.
    """
    qml.Rot(w_pre[0], w_pre[1], w_pre[2], wires=center_wire)

    for neighbor_w in neighbor_wires:
        qml.Rot(agg[0], agg[1], agg[2], wires=neighbor_w)
        qml.CNOT(wires=[center_wire, neighbor_w])

    qml.Rot(w_post[0], w_post[1], w_post[2], wires=center_wire)


def qgcn_enhance_layer_new(inputs, strong, inits, w_pre, agg, w_post):
    """
    inputs: flat [edge_0 ... edge_{E-1}, center, neigh_0 ... neigh_{E-1}], feat_dim = 2.
    E (number of sampled neighbors) is read from the input size, so it may vary per call.

    Wires: edges 0..E-1 | center E | neighbors E+1..2E   (no auxiliary qubit)

    Weight shapes: strong (L, 4), inits (L, 4), w_pre (3,), agg (3,), w_post (3,)
    """
    feat_dim = 2
    inputs = inputs.reshape(-1, feat_dim)

    num_edges = (inputs.shape[0] - 1) // 2
    num_nodes = num_edges + 1

    adjacency_matrix, vertex_features = inputs[:num_edges, :], inputs[num_edges:, :]

    center_wire = num_edges
    neighbor_wires = [center_wire + i + 1 for i in range(num_edges)]

    # Encoding
    for i in range(num_edges):
        qml.RY(adjacency_matrix[i][0], wires=i)
        qml.RZ(adjacency_matrix[i][1], wires=i)

    for i in range(num_nodes):
        qml.RY(vertex_features[i][0], wires=center_wire + i)
        qml.RZ(vertex_features[i][1], wires=center_wire + i)

    # MSG (edge <-> neighbor, center is not used)
    for i in range(num_edges):
        entangle_circuit(strong=strong, inits=inits,
                         wires=[i, center_wire, neighbor_wires[i]])

    # AGG
    aggregate_circuit(w_pre, agg, w_post, center_wire, neighbor_wires)

    # Measurement: Bloch vector of the center qubit
    return [
        qml.expval(qml.PauliX(center_wire)),
        qml.expval(qml.PauliY(center_wire)),
        qml.expval(qml.PauliZ(center_wire)),
    ]


def qgcn_enhance_layer_new_batched(inputs, strong, inits, w_pre, agg, w_post):
    """
    inputs:
      - shape [flat_dim] cho 1 sample
      - hoặc [B, flat_dim] cho batch

    Mỗi sample: [edge_0 ... edge_{K-1}, center, neigh_0 ... neigh_{K-1}], feat_dim = 2
    K cố định trong 1 batch và được suy ra từ flat_dim = (2K + 1) * feat_dim.

    Wires: edges 0..K-1 | center K | neighbors K+1..2K   (no auxiliary qubit)

    Weight shapes: strong (L, 4), inits (L, 4), w_pre (3,), agg (3,), w_post (3,)
    """
    feat_dim = 2

    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)   # [1, flat_dim]

    batch_size = inputs.shape[0]
    rows_per_sample = inputs.shape[1] // feat_dim  # edges + center + neighbors
    num_edges = (rows_per_sample - 1) // 2
    num_nodes = num_edges + 1
    inputs = inputs.reshape(batch_size, rows_per_sample, feat_dim)

    edge_start = 0
    node_start = num_edges
    center_wire = node_start
    neighbor_wires = [node_start + i + 1 for i in range(num_edges)]

    # 1) Encode edge features
    for i in range(num_edges):
        qml.RY(inputs[:, i, 0], wires=edge_start + i)
        qml.RZ(inputs[:, i, 1], wires=edge_start + i)

    # 2) Encode node features
    for i in range(num_nodes):
        qml.RY(inputs[:, num_edges + i, 0], wires=node_start + i)
        qml.RZ(inputs[:, num_edges + i, 1], wires=node_start + i)

    # 3) MSG (edge <-> neighbor, center is not used)
    for i in range(num_edges):
        entangle_circuit(
            strong=strong,
            inits=inits,
            wires=[edge_start + i, center_wire, neighbor_wires[i]]
        )

    # 4) AGG
    aggregate_circuit(w_pre, agg, w_post, center_wire, neighbor_wires)

    # 5) Readout: Bloch vector of the center qubit
    return [
        qml.expval(qml.PauliX(center_wire)),
        qml.expval(qml.PauliY(center_wire)),
        qml.expval(qml.PauliZ(center_wire)),
    ]


class ClassicalStarLayer(nn.Module):
    """
    Classical control for the star PQC: same input, same output size, same place in the
    pipeline, and a parameter count matched to the PQC it replaces.

    Input : [B, (2k + 1) * 2]  rows = [edge_0..edge_{k-1}, center, neigh_0..neigh_{k-1}]
            (the same encoding angles the PQC receives; k may differ between calls)
    Output: [B, out_dim] in (-1, 1), like expectation values

        m_i = tanh(W_msg [edge_i, neigh_i] + b_msg)        shared over neighbors, width h
        out = tanh(W_upd [center, sum_i m_i] + b_upd)

    h is the width whose parameter count 5h + (2 + h) * out_dim + out_dim is closest to
    `target_params` (h = 1 gives 17 for out_dim = 3: exactly the new AGG circuit).
    """

    def __init__(self, out_dim, target_params, feat_dim=2):
        super().__init__()
        self.feat_dim = feat_dim

        def count(h):
            return (2 * feat_dim * h + h) + ((feat_dim + h) * out_dim + out_dim)

        h = 1
        while abs(count(h + 1) - target_params) < abs(count(h) - target_params):
            h += 1
        self.msg = nn.Linear(2 * feat_dim, h)
        self.upd = nn.Linear(feat_dim + h, out_dim)

    def forward(self, inputs):
        if inputs.ndim == 1:
            inputs = inputs.unsqueeze(0)
        batch_size = inputs.shape[0]
        rows = inputs.shape[1] // self.feat_dim
        k = (rows - 1) // 2
        x = inputs.reshape(batch_size, rows, self.feat_dim)

        edges, center, neighbors = x[:, :k], x[:, k], x[:, k + 1:]
        messages = torch.tanh(self.msg(torch.cat([edges, neighbors], dim=-1)))   # [B, k, h]
        aggregated = messages.sum(dim=1)                                         # [B, h]
        return torch.tanh(self.upd(torch.cat([center, aggregated], dim=-1)))     # [B, out_dim]


def small_normal_init(tensor):
    return torch.nn.init.normal_(tensor, mean=0.0, std=0.1)

def uniform_pi_init(tensor):
    return nn.init.uniform_(tensor, a=0.0, b=np.pi)

def identity_block_init(tensor):
    with torch.no_grad():
        tensor.zero_()
        if tensor.ndim < 1:
            return tensor  # scalar param

        # Total number of parameters
        total_params = tensor.numel()
        num_active = max(1, total_params // 3)

        # Flatten, randomize, and reshape
        flat = tensor.view(-1)
        active_idx = torch.randperm(flat.shape[0])[:num_active]
        flat[active_idx] = torch.randn_like(flat[active_idx]) * 0.1

        return tensor
    
def input_process(tensor):
    """
    Classical feature h [..., 2] -> encoding angles [..., 2], used at every hop,
    for nodes and edges alike, right before the RY/RZ encoding gates:

        theta (RY angle) = (tanh(h[..., 0]) + 1) * pi / 2   -> (0, pi)
        phi   (RZ angle) =  tanh(h[..., 1]) * pi            -> (-pi, pi)

    h itself is never squashed: only the copy that goes to the circuit is mapped.
    """
    if tensor.shape[-1] != 2:
        raise ValueError(
            f"input_process expects 2 features per qubit (RY, RZ), got last dim {tensor.shape[-1]}"
        )
    t = torch.tanh(tensor)
    theta = (t[..., 0] + 1.0) * (np.pi / 2)
    phi = t[..., 1] * np.pi
    return torch.stack([theta, phi], dim=-1)


class QGNNGraphClassifier(nn.Module):
    def __init__(self, q_dev, w_shapes, hidden_dim, node_input_dim=1, edge_input_dim=1,
                 graphlet_size=4, hop_neighbor=1, num_classes=2, one_hot=0, new_agg=False):
        super().__init__()
        # new_agg=True -> qgcn_enhance_layer_new (w_shapes keys: strong, inits, w_pre, agg, w_post)
        self.new_agg = new_agg
        self.hidden_dim = hidden_dim
        self.graphlet_size = graphlet_size
        self.one_hot = one_hot
        self.hop_neighbor = hop_neighbor
        self.pqc_dim = 2 # number of feat per pqc for each node
        self.chunk = 1
        self.final_dim = self.pqc_dim * self.chunk # 2
        self.pqc_out = 3 # probs?
        print(f"Hidden dim: {self.hidden_dim}")
        
        
        self.qconvs = nn.ModuleDict()
        self.upds = nn.ModuleDict()
        self.aggs = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        
        if self.one_hot:
            self.node_input_dim = 1
            self.edge_input_dim = 1
        else:
            self.node_input_dim = node_input_dim
            self.edge_input_dim = edge_input_dim if edge_input_dim > 0 else 1

        
        self.input_node = MLP(
                    [self.node_input_dim, self.hidden_dim, self.final_dim],
                    act='leaky_relu', 
                    norm='batch_norm', 
                    dropout=0.0
            )

        self.input_edge = MLP(
                    [self.edge_input_dim, self.hidden_dim, self.pqc_dim],
                    act='leaky_relu', 
                    norm='batch_norm', 
                    dropout=0.0
            )
        
        q_layer_fn = qgcn_enhance_layer_new if self.new_agg else qgcn_enhance_layer
        for i in range(self.hop_neighbor):
            qnode = qml.QNode(q_layer_fn, q_dev,  interface="torch")
            self.qconvs[f"lay{i+1}"] = qml.qnn.TorchLayer(qnode, w_shapes, uniform_pi_init)

            self.upds[f"lay{i+1}"] = MLP(
                    [self.pqc_dim + self.pqc_out, self.hidden_dim, self.pqc_dim],
                    act='leaky_relu',
                    norm=None, dropout=0.4
            )

            self.norms[f"lay{i+1}"] = nn.LayerNorm(self.pqc_dim)

        self.graph_head = MLP(
                [self.final_dim, self.hidden_dim, self.hidden_dim, num_classes],
                act='leaky_relu',
                norm='batch_norm',
                dropout=0.1
        )
        self.lin1 = nn.Linear(self.final_dim, self.hidden_dim)
        self.classifier = nn.Linear(self.hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.4)

    def sampling_neighbors(self, neighbor_ids, edge_ids):
        # if neighbor_ids.numel() == 0:
        #     return neighbor_ids, edge_ids

        if neighbor_ids.numel() > self.graphlet_size - 1:
            perm = torch.randperm(neighbor_ids.numel())[:self.graphlet_size - 1]
            neighbor_ids = neighbor_ids[perm]
            edge_ids = edge_ids[perm]

        return neighbor_ids, edge_ids

    def forward(self, node_feat, edge_attr, edge_index, batch):
        edge_index = edge_index.t()
        num_nodes = node_feat.size(0)
        num_nodes_model = self.graphlet_size
        num_edges_model = self.graphlet_size - 1

        if edge_attr is None:
            edge_attr = torch.ones((edge_index.size(0), self.edge_input_dim), device=node_feat.device)

        edge_features = edge_attr.float()
        node_features = node_feat.float()

        edge_features = self.input_edge(edge_features)
        node_features = self.input_node(node_features)

        # node_features is the classical feature h and is never squashed; its encoding
        # angles are recomputed from h at every hop (node_angles). Edges are not updated,
        # so edge_features holds the edge encoding angles, computed once.
        # # node_features = node_features + 0.01 * torch.randn_like(node_features)
        edge_features = input_process(edge_features)


        idx_dict = {
            (int(u), int(v)): i
            for i, (u, v) in enumerate(edge_index.tolist())
        }
        

        adj_mtx = torch.zeros((num_nodes, num_nodes), dtype=torch.int)
        adj_mtx[edge_index[:, 0], edge_index[:, 1]] = 1
        adj_mtx[edge_index[:, 1], edge_index[:, 0]] = 1
        
        
        for i in range(self.hop_neighbor):
            subgraphs = star_subgraph(adj_mtx.cpu().numpy(), subgraph_size=self.graphlet_size)
            node_upd = torch.zeros((num_nodes, self.final_dim), device=node_features.device)
            q_layer = self.qconvs[f"lay{i+1}"]
            upd_layer = self.upds[f"lay{i+1}"]
            norm_layer = self.norms[f"lay{i+1}"]
            node_angles = input_process(node_features)  # encoding angles of h for this hop

            # updates_node = node_features.clone() 
            
            centers = []
            updates = []
            
            ## FIXME: #####################################
            dst_indices = torch.unique(edge_index[:,1])
            perm = torch.randperm(dst_indices.shape[0])
            dst_indices = dst_indices[perm].tolist()
            for center in dst_indices:
                neighbor_mask = (edge_index[:,1] == center)
                neighbor_ids = edge_index[:,0][neighbor_mask]
                edge_ids = torch.nonzero(neighbor_mask, as_tuple=False).squeeze()
                neighbor_ids, edge_ids  = self.sampling_neighbors(neighbor_ids, edge_ids)
                
                
                center_ft = node_angles[center]
                neighbors = node_angles[neighbor_ids]
                n_feat = torch.cat([center_ft.unsqueeze(0), neighbors], dim=0)
                e_feat = edge_features[edge_ids.view(-1)]
                inputs = torch.cat([e_feat, n_feat], dim=0)     
                # print(center)
                # print(neighbor_ids)
                # prin 
            ## TODO: #######################################
            # for sub in subgraphs:
            #     center, *neighbors = sub

            #     n_feat = node_features[sub] 
            #     # edge_idxs = [ idx_dict[(center, int(n))] for n in neighbors ]
            #     edge_idxs = [
            #         idx_dict[(min(center, int(n)), max(center, int(n)))] 
            #         for n in neighbors 
            #     ]
            #     e_feat    = edge_features[edge_idxs]  
            #     inputs = torch.cat([e_feat, n_feat], dim=0)        
            ## TODO: #####################################

                all_msg = q_layer(inputs.flatten())
                aggr = all_msg
                # aggr = input_process(all_msg)
                update_vec = upd_layer(torch.cat([node_features[center], aggr], dim=0))
            
                centers.append(center)
                updates.append(update_vec)
            
            centers = torch.tensor(centers, device=node_features.device)
            updates = torch.stack(updates, dim=0) 
            updates_node = torch.zeros_like(node_features)
            updates_node = updates_node.index_add(0, centers, updates)
            
            node_features = norm_layer(updates_node) + node_features # No ReLU

        graph_embedding = global_add_pool(node_features, batch)

        return self.graph_head(graph_embedding)

    
    
class QGNN_HetNodeClassifier(nn.Module):
    def __init__(self, q_dev, w_shapes, hidden_dim, node_input_dim={}, edge_input_dim=1,
                 graphlet_size=4, hop_neighbor=1, num_classes=2, meta=['UE', 'AP']):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.graphlet_size = graphlet_size
        self.hop_neighbor = hop_neighbor
        self.pqc_dim = 2 # number of feat per pqc for each node
        self.chunk = 1
        self.final_dim = self.pqc_dim * self.chunk # 2
        self.pqc_out = 3 # probs?
        print(f"Hidden dim: {self.hidden_dim}")
        
        
        self.qconvs = nn.ModuleDict()
        self.upds = nn.ModuleDict()
        self.aggs = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        
        self.node_input_dim = {}
        self.edge_input_dim = {}
        
        for node_type in meta:
            self.node_input_dim[node_type] = node_input_dim[node_type]
            self.edge_input_dim[node_type] = edge_input_dim[node_type] if edge_input_dim[node_type] > 0 else 1

            
            self.input_node[node_type] = MLP(
                        [self.node_input_dim[node_type], self.hidden_dim, self.final_dim],
                        act='leaky_relu', 
                        norm='batch_norm', 
                        dropout=0.1
                )

            self.input_edge[node_type] = MLP(
                        [self.edge_input_dim[node_type], self.hidden_dim, self.pqc_dim],
                        act='leaky_relu', 
                        norm='batch_norm', 
                        dropout=0.1
                )
            
            for i in range(self.hop_neighbor):
                qnode = qml.QNode(qgcn_enhance_layer, q_dev,  interface="torch")
                self.qconvs[f"lay{i+1}"] = qml.qnn.TorchLayer(qnode, w_shapes, uniform_pi_init)
                
                self.upds[f"lay{i+1}"] = MLP(
                        [self.pqc_dim + self.pqc_out, self.hidden_dim, self.pqc_dim],
                        act='leaky_relu', 
                        norm=None, dropout=0.1
                )
                
                self.norms[f"lay{i+1}_{node_type}"] = nn.LayerNorm(self.pqc_dim)
            
        self.final_layer = MLP(
                [self.final_dim, self.hidden_dim, self.hidden_dim, num_classes],
                act='leaky_relu', 
                norm='batch_norm', 
                dropout=0.1
        ) 
        
    def sampling_neighbors(self, neighbor_ids, edge_ids):
        # if neighbor_ids.numel() == 0:
        #     return neighbor_ids, edge_ids

        if neighbor_ids.numel() > self.graphlet_size - 1:
            perm = torch.randperm(neighbor_ids.numel())[:self.graphlet_size - 1]
            neighbor_ids = neighbor_ids[perm]
            edge_ids = edge_ids[perm]
            
        return neighbor_ids, edge_ids
        
    def forward(self, x_dict, edge_attr_dict, edge_index_dict, batch_dict):        
        for node_type, node_feat in x_dict.items():
            x_dict[node_type] = self.input_node[node_type](node_feat.float())
        
        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type
            edge_attr_dict[edge_type] = self.input_edge[dst_type](edge_attr_dict[edge_type].float())
        
        
        
        for i in range(self.hop_neighbor):
            for edge_type, edge_index in edge_index_dict.items():
                q_layer = self.qconvs[f"lay{i+1}_{dst_type}"]
                upd_layer = self.upds[f"lay{i+1}_{dst_type}"]
                norm_layer = self.norms[f"lay{i+1}_{dst_type}"]

                edge_attr = edge_attr_dict[edge_type]
                src_feat = x_dict[src_type]
                dst_feat = x_dict[dst_type]

                # Encoding angles: recomputed from the classical features (never squashed)
                # every time they go to the circuit.
                edge_ang = input_process(edge_attr)
                src_ang = input_process(src_feat)
                dst_ang = input_process(dst_feat)
                
                centers = []
                updates = []
            
                dst_indices = torch.unique(edge_index[:,1])
                perm = torch.randperm(dst_indices.shape[0])
                dst_indices = dst_indices[perm].tolist()
                for dst_idx in dst_indices:
                    neighbor_mask = (edge_index[1] == dst_idx)
                    neighbor_ids = edge_index[0][neighbor_mask]
                    edge_ids = torch.nonzero(neighbor_mask, as_tuple=False).squeeze()
                    neighbor_ids, edge_ids  = self.sampling_neighbors(neighbor_ids, edge_ids)
                    
                    center = dst_feat[dst_idx]
                    neighbors = src_ang[neighbor_ids]
                    n_feat = torch.cat([dst_ang[dst_idx].unsqueeze(0), neighbors], dim=0)
                    e_feat = edge_ang[edge_ids.view(-1)]
                    
                    inputs = torch.cat([e_feat, n_feat], dim=0)
                    all_msg = q_layer(inputs.flatten())
                    aggr = all_msg
                    update_dst = upd_layer(torch.cat([center, aggr], dim=0))
                    updates.append(update_dst)
                    centers.append(dst_idx)
                
                centers = torch.tensor(centers, device=dst_feat.device)
                updates = torch.stack(updates, dim=0)
                updates_node = torch.zeros_like(dst_feat)
                updates_node = updates_node.index_add(0, centers, updates)
                

                x_dict[dst_type] = norm_layer(x_dict[dst_type] + updates_node)
        
        return torch.sigmoid(self.final_layer(x_dict['UE'])) # Check the node_type?
    
    
    
class QGNNNodeClassifier(nn.Module):
    def __init__(self, q_dev, w_shapes, hidden_dim, node_input_dim=1, edge_input_dim=1,
                 graphlet_size=4, hop_neighbor=1, num_classes=2, one_hot=0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.graphlet_size = graphlet_size
        self.one_hot = one_hot
        self.hop_neighbor = hop_neighbor
        self.pqc_dim = 2 # number of feat per pqc for each node
        self.chunk = 1
        self.final_dim = self.pqc_dim * self.chunk # 2
        self.pqc_out = 2 # probs?
        print(f"Hidden dim: {self.hidden_dim}")
        
        
        self.qconvs = nn.ModuleDict()
        self.upds = nn.ModuleDict()
        self.aggs = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        
        if self.one_hot:
            self.node_input_dim = 1
            self.edge_input_dim = 1
        else:
            self.node_input_dim = node_input_dim
            self.edge_input_dim = edge_input_dim if edge_input_dim > 0 else 1

        
        self.input_node = MLP(
                    [self.node_input_dim, self.hidden_dim, self.final_dim],
                    act='leaky_relu', 
                    norm='batch_norm', 
                    dropout=0.2
            )

        self.input_edge = MLP(
                    [self.edge_input_dim, self.hidden_dim, self.pqc_dim],
                    act='leaky_relu', 
                    norm='batch_norm', 
                    dropout=0.2
            )
        
        for i in range(self.hop_neighbor):
            qnode = qml.QNode(qgcn_enhance_layer, q_dev,  interface="torch")
            self.qconvs[f"lay{i+1}"] = qml.qnn.TorchLayer(qnode, w_shapes, uniform_pi_init)
            
            self.upds[f"lay{i+1}"] = MLP(
                    [self.pqc_dim + self.pqc_out, self.hidden_dim, self.pqc_dim],
                    act='leaky_relu', 
                    norm=None, dropout=0.2
            )
            
            self.norms[f"lay{i+1}"] = nn.LayerNorm(self.pqc_dim)
            
        self.graph_head = MLP(
                [self.final_dim, self.hidden_dim, self.hidden_dim, num_classes],
                act='log_softmax', 
                norm='batch_norm', 
                dropout=0.2
        ) 
        self.lin1 = nn.Linear(self.final_dim, self.hidden_dim)
        self.classifier = nn.Linear(self.hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.4)
        
    def sampling_neighbors(self, neighbor_ids, edge_ids):
        # if neighbor_ids.numel() == 0:
        #     return neighbor_ids, edge_ids

        if neighbor_ids.numel() > self.graphlet_size - 1:
            perm = torch.randperm(neighbor_ids.numel())[:self.graphlet_size - 1]
            neighbor_ids = neighbor_ids[perm]
            edge_ids = edge_ids[perm]
            
        return neighbor_ids, edge_ids
        
    def forward(self, node_feat, edge_attr, edge_index, batch):
        edge_index = edge_index.t()
        num_nodes = node_feat.size(0)
        num_nodes_model = self.graphlet_size
        num_edges_model = self.graphlet_size - 1
        
        if edge_attr is None:
            edge_attr = torch.ones((edge_index.size(0), self.edge_input_dim), device=node_feat.device)
        
        edge_features = edge_attr.float()
        node_features = node_feat.float()
        
        edge_features = self.input_edge(edge_features)
        node_features = self.input_node(node_features)
        
        # node_features is the classical feature h and is never squashed; its encoding
        # angles are recomputed from h at every hop (node_angles). Edges are not updated,
        # so edge_features holds the edge encoding angles, computed once.
        edge_features = input_process(edge_features)
        
        
        for i in range(self.hop_neighbor):
            q_layer = self.qconvs[f"lay{i+1}"]
            upd_layer = self.upds[f"lay{i+1}"]
            norm_layer = self.norms[f"lay{i+1}"]
            node_angles = input_process(node_features)  # encoding angles of h for this hop
            
            centers = []
            updates = []
            
            dst_indices = torch.unique(edge_index[:,1])
            perm = torch.randperm(dst_indices.shape[0])
            dst_indices = dst_indices[perm].tolist()
            for center in dst_indices:
                neighbor_mask = (edge_index[:,1] == center)
                neighbor_ids = edge_index[:,0][neighbor_mask]
                edge_ids = torch.nonzero(neighbor_mask, as_tuple=False).squeeze()
                neighbor_ids, edge_ids  = self.sampling_neighbors(neighbor_ids, edge_ids)
                
                
                center_ft = node_angles[center]
                neighbors = node_angles[neighbor_ids]
                n_feat = torch.cat([center_ft.unsqueeze(0), neighbors], dim=0)
                e_feat = edge_features[edge_ids.view(-1)]
                # e_feat = torch.ones_like(e_feat)
                inputs = torch.cat([e_feat, n_feat], dim=0)     

                all_msg = q_layer(inputs.flatten())
                aggr = all_msg
                update_vec = upd_layer(torch.cat([node_features[center], aggr], dim=0))
            
                centers.append(center)
                updates.append(update_vec)
            
            centers = torch.tensor(centers, device=node_features.device)
            updates = torch.stack(updates, dim=0) 
            updates_node = torch.zeros_like(node_features)
            updates_node = updates_node.index_add(0, centers, updates)
            
            node_features = norm_layer(updates_node + node_features) # No ReLU
        node_features = F.sigmoid(node_features)

        return self.final_layer(node_features)
    
    
##
class QGNN_MUTAG(nn.Module):
    def __init__(self, q_dev, w_shapes, hidden_dim, node_input_dim=1, edge_input_dim=1,
                 graphlet_size=4, hop_neighbor=1, num_classes=2, one_hot=0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.graphlet_size = graphlet_size
        self.one_hot = one_hot
        self.hop_neighbor = hop_neighbor
        self.pqc_dim = 2 # number of feat per pqc for each node
        self.chunk = 1
        self.final_dim = self.pqc_dim * self.chunk # 2
        self.pqc_out = 3 # probs?
        
        self.qconvs = nn.ModuleDict()
        self.upds = nn.ModuleDict()
        self.aggs = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        
        if self.one_hot:
            self.node_input_dim = 1
            self.edge_input_dim = 1
        else:
            self.node_input_dim = node_input_dim
            self.edge_input_dim = edge_input_dim if edge_input_dim > 0 else 1

        
        self.input_node = MLP(
                    [self.node_input_dim, self.hidden_dim, self.final_dim],
                    act='leaky_relu', 
                    norm='batch_norm', 
                    dropout=0.1
            )

        self.input_edge = MLP(
                    [self.edge_input_dim, self.hidden_dim, self.pqc_dim],
                    act='leaky_relu', 
                    norm='batch_norm', 
                    dropout=0.1
            )
        
        for i in range(self.hop_neighbor):
            qnode = qml.QNode(qgcn_enhance_layer, q_dev,  interface="torch")
            self.qconvs[f"lay{i+1}"] = qml.qnn.TorchLayer(qnode, w_shapes, uniform_pi_init)
            
            self.upds[f"lay{i+1}"] = MLP(
                    [self.pqc_dim + self.pqc_out, self.hidden_dim, self.pqc_dim],
                    act='leaky_relu', 
                    norm=None, dropout=0.1
            )
            
            self.norms[f"lay{i+1}"] = nn.LayerNorm(self.pqc_dim)
            
        self.graph_head = MLP(
                [self.final_dim, self.hidden_dim, self.hidden_dim, num_classes],
                act='leaky_relu', 
                norm='batch_norm', 
                dropout=0.1
        ) 
        
    def sampling_neighbors(self, neighbor_ids, edge_ids):
        if neighbor_ids.numel() > self.graphlet_size - 1:
            perm = torch.randperm(neighbor_ids.numel())[:self.graphlet_size - 1]
            neighbor_ids = neighbor_ids[perm]
            edge_ids = edge_ids[perm]
            
        return neighbor_ids, edge_ids
        
    def forward(self, node_feat, edge_attr, edge_index, batch):
        edge_index = edge_index.t()
        num_nodes = node_feat.size(0)

        if edge_attr is None:
            edge_attr = torch.ones((edge_index.size(0), self.edge_input_dim), device=node_feat.device)
        
        edge_features = edge_attr.float()
        node_features = node_feat.float()
        
        edge_features = self.input_edge(edge_features)
        node_features = self.input_node(node_features)
        
        # node_features is the classical feature h and is never squashed; its encoding
        # angles are recomputed from h at every hop (node_angles). Edges are not updated,
        # so edge_features holds the edge encoding angles, computed once.
        edge_features = input_process(edge_features)
        
        for i in range(self.hop_neighbor):
            q_layer = self.qconvs[f"lay{i+1}"]
            upd_layer = self.upds[f"lay{i+1}"]
            norm_layer = self.norms[f"lay{i+1}"]
            node_angles = input_process(node_features)  # encoding angles of h for this hop

            centers = []
            updates = []
            
            dst_indices = torch.unique(edge_index[:,1])
            perm = torch.randperm(dst_indices.shape[0])
            dst_indices = dst_indices[perm].tolist()
            for center in dst_indices:
                neighbor_mask = (edge_index[:,1] == center)
                neighbor_ids = edge_index[:,0][neighbor_mask]
                edge_ids = torch.nonzero(neighbor_mask, as_tuple=False).squeeze()
                neighbor_ids, edge_ids  = self.sampling_neighbors(neighbor_ids, edge_ids)
                
                
                center_ft = node_angles[center]
                neighbors = node_angles[neighbor_ids]
                n_feat = torch.cat([center_ft.unsqueeze(0), neighbors], dim=0)
                e_feat = edge_features[edge_ids.view(-1)]
                inputs = torch.cat([e_feat, n_feat], dim=0)     

                all_msg = q_layer(inputs.flatten())
                aggr = all_msg
                update_vec = upd_layer(torch.cat([node_features[center], aggr], dim=0))
            
                centers.append(center)
                updates.append(update_vec)
            
            centers = torch.tensor(centers, device=node_features.device)
            updates = torch.stack(updates, dim=0) 
            updates_node = torch.zeros_like(node_features)
            updates_node = updates_node.index_add(0, centers, updates)
            
            node_features = norm_layer(updates_node) + node_features # No ReLU
        graph_embedding = global_add_pool(node_features, batch)
        graph_embedding = F.relu(graph_embedding)

        return F.log_softmax(self.graph_head(graph_embedding), dim=-1)


# class QGNNGraphClassifier_Batched(nn.Module):
#     """
#     Vectorized version of QGNNGraphClassifier.

#     Key optimization: instead of calling q_layer once per center node
#     (N_nodes × hop_neighbor total QNode calls), we:
#       1. Pre-build all subgraph inputs and pad them to a fixed size.
#       2. Stack them into a single batch tensor [N_centers, flat_input_size].
#       3. Call q_layer ONCE per hop with the full batch, using PennyLane's
#          qml.batch_input transform for batched device execution.
#       4. Run upd_layer (MLP) once on the whole batch in one go.

#     Total QNode calls: hop_neighbor  (vs. N_nodes × hop_neighbor before).

#     Note: requires PennyLane >= 0.30 and a device that supports batch_input
#     (default.qubit, lightning.qubit, etc.).
#     """

#     def __init__(self, q_dev, w_shapes, hidden_dim, node_input_dim=1, edge_input_dim=1,
#                  graphlet_size=4, hop_neighbor=1, num_classes=2, one_hot=0):
#         super().__init__()
#         self.hidden_dim = hidden_dim
#         self.graphlet_size = graphlet_size
#         self.one_hot = one_hot
#         self.hop_neighbor = hop_neighbor
#         self.pqc_dim = 2
#         self.chunk = 1
#         self.final_dim = self.pqc_dim * self.chunk
#         self.pqc_out = 4
#         print(f"Hidden dim: {self.hidden_dim}")

#         self.qconvs = nn.ModuleDict()
#         self.upds = nn.ModuleDict()
#         self.norms = nn.ModuleDict()

#         if self.one_hot:
#             self.node_input_dim = 1
#             self.edge_input_dim = 1
#         else:
#             self.node_input_dim = node_input_dim
#             self.edge_input_dim = edge_input_dim if edge_input_dim > 0 else 1

#         self.input_node = MLP(
#             [self.node_input_dim, self.hidden_dim, self.final_dim],
#             act='leaky_relu', norm='batch_norm', dropout=0.0
#         )
#         self.input_edge = MLP(
#             [self.edge_input_dim, self.hidden_dim, self.pqc_dim],
#             act='leaky_relu', norm='batch_norm', dropout=0.0
#         )

#         for i in range(self.hop_neighbor):
#             # Wrap QNode with batch_input so a [N, flat_size] tensor is
#             # processed in one batched device execution instead of N calls.
#             qnode = qml.batch_input(
#                 qml.QNode(qgcn_enhance_layer, q_dev, interface="torch"),
#                 argnum=0
#             )
#             self.qconvs[f"lay{i+1}"] = qml.qnn.TorchLayer(qnode, w_shapes, uniform_pi_init)

#             self.upds[f"lay{i+1}"] = MLP(
#                 [self.pqc_dim + self.pqc_out, self.hidden_dim, self.pqc_dim],
#                 act='leaky_relu', norm=None, dropout=0.4
#             )
#             self.norms[f"lay{i+1}"] = nn.LayerNorm(self.pqc_dim)

#         self.graph_head = MLP(
#             [self.final_dim, self.hidden_dim, self.hidden_dim, num_classes],
#             act='leaky_relu', norm='batch_norm', dropout=0.1
#         )

#     def sampling_neighbors(self, neighbor_ids, edge_ids):
#         if neighbor_ids.numel() > self.graphlet_size - 1:
#             perm = torch.randperm(neighbor_ids.numel())[:self.graphlet_size - 1]
#             neighbor_ids = neighbor_ids[perm]
#             edge_ids = edge_ids[perm]
#         return neighbor_ids, edge_ids

#     def _build_subgraph_input(self, center, node_features, edge_features, edge_index):
#         """
#         Build a *fixed-size* flat input tensor for one center node.
#         Pads to graphlet_size edges and graphlet_size nodes with zeros so that
#         all centers produce the same flat_input_size and can be batched.
#         """
#         neighbor_mask = (edge_index[:, 1] == center)
#         neighbor_ids = edge_index[:, 0][neighbor_mask]
#         edge_ids = torch.nonzero(neighbor_mask, as_tuple=False).squeeze()
#         neighbor_ids, edge_ids = self.sampling_neighbors(neighbor_ids, edge_ids)

#         center_ft = node_features[center]
#         neighbors = node_features[neighbor_ids]
#         n_feat = torch.cat([center_ft.unsqueeze(0), neighbors], dim=0)
#         e_feat = edge_features[edge_ids.view(-1)]

#         num_edges_model = self.graphlet_size - 1
#         num_nodes_model = self.graphlet_size

#         # Zero-pad missing edges / nodes to fixed graphlet_size
#         if e_feat.shape[0] < num_edges_model:
#             pad = torch.zeros(num_edges_model - e_feat.shape[0], self.pqc_dim,
#                               device=e_feat.device)
#             e_feat = torch.cat([e_feat, pad], dim=0)

#         if n_feat.shape[0] < num_nodes_model:
#             pad = torch.zeros(num_nodes_model - n_feat.shape[0], self.pqc_dim,
#                               device=n_feat.device)
#             n_feat = torch.cat([n_feat, pad], dim=0)

#         # Layout matches qgcn_enhance_layer expectation: [edges | nodes] flattened
#         return torch.cat([e_feat, n_feat], dim=0).flatten()

#     def forward(self, node_feat, edge_attr, edge_index, batch):
#         edge_index = edge_index.t()

#         if edge_attr is None:
#             edge_attr = torch.ones((edge_index.size(0), self.edge_input_dim),
#                                    device=node_feat.device)

#         edge_features = self.input_edge(edge_attr.float())
#         node_features = self.input_node(node_feat.float())
#         node_features = input_process(node_features)
#         edge_features = input_process(edge_features)

#         for i in range(self.hop_neighbor):
#             q_layer = self.qconvs[f"lay{i+1}"]
#             upd_layer = self.upds[f"lay{i+1}"]
#             norm_layer = self.norms[f"lay{i+1}"]

#             dst_indices = torch.unique(edge_index[:, 1])
#             perm = torch.randperm(dst_indices.shape[0])
#             dst_indices = dst_indices[perm]  # keep as tensor for index_add

#             # ── Build batch of subgraph inputs ──────────────────────────────
#             # Python loop only over cheap tensor-indexing; QNode is NOT called here.
#             all_inputs = torch.stack([
#                 self._build_subgraph_input(int(c), node_features, edge_features, edge_index)
#                 for c in dst_indices
#             ], dim=0)  # [N_centers, flat_input_size]

#             # ── Single batched QNode call ────────────────────────────────────
#             # qml.batch_input executes the circuit for every row in one shot.
#             all_msgs = q_layer(all_inputs)  # [N_centers, pqc_out]

#             # ── Vectorized MLP update (one call for the full batch) ──────────
#             center_feats = node_features[dst_indices]  # [N_centers, pqc_dim]
#             updates = upd_layer(torch.cat([center_feats, all_msgs], dim=1))  # [N_centers, pqc_dim]

#             updates_node = torch.zeros_like(node_features)
#             updates_node = updates_node.index_add(0, dst_indices, updates)
#             node_features = norm_layer(updates_node) + node_features

#         graph_embedding = global_add_pool(node_features, batch)
#         return self.graph_head(graph_embedding)





class QGNNGraphClassifier_Batched(nn.Module):
    def __init__(
        self,
        q_dev,
        w_shapes,
        hidden_dim,
        node_input_dim=1,
        edge_input_dim=1,
        graphlet_size=4,
        hop_neighbor=1,
        num_classes=2,
        one_hot=0,
        new_agg=False,
        no_pad=False,
        norm='layer',
        classical_control=False,
    ):
        super().__init__()
        # classical_control=True -> every PQC is replaced by a ClassicalStarLayer with a matched
        # parameter count; everything else (input MLPs, star sampling, encoding angles, update MLP,
        # norm, readout) is unchanged. Real neighbors only: no padding in this mode.
        self.classical_control = classical_control
        # norm applied to the update before the residual sum: h = norm(update) + h
        #   'layer' -> nn.LayerNorm(2)   (default; over 2 features it keeps only the sign of a - b)
        #   'batch' -> nn.BatchNorm1d(2) (per feature, across the nodes of the batch)
        #   'none'  -> no normalisation
        if norm not in ('layer', 'batch', 'none'):
            raise ValueError(f"norm must be 'layer', 'batch' or 'none', got {norm!r}")
        self.norm = norm
        self.q_dev = q_dev
        self.hidden_dim = hidden_dim
        self.graphlet_size = graphlet_size
        self.hop_neighbor = hop_neighbor
        self.one_hot = one_hot
        # new_agg=True -> qgcn_enhance_layer_new_batched (w_shapes keys: strong, inits, w_pre, agg, w_post)
        self.new_agg = new_agg
        # no_pad=True -> centers with fewer than K neighbors run a smaller circuit instead of zero-padding
        self.no_pad = no_pad
        if self.no_pad and not self.new_agg:
            raise ValueError(
                "no_pad=True needs new_agg=True: qgcn_enhance_layer_batched has a fixed "
                "number of neighbors (update.shape[0]) and cannot run without padding."
            )

        self.pqc_dim = 2
        self.final_dim = 2
        self.pqc_out = 3 if self.new_agg else 4
        self.max_neighbors = graphlet_size - 1
        # edge_input_dim <= 0 (e.g. --no_Edge) -> edge qubits are left in |0>, see forward()
        self.use_edge_attr = edge_input_dim > 0

        if self.one_hot:
            self.node_input_dim = 1
            self.edge_input_dim = 1
        else:
            self.node_input_dim = node_input_dim
            self.edge_input_dim = edge_input_dim if edge_input_dim > 0 else 1

        self.input_node = MLP(
            [self.node_input_dim, hidden_dim, self.final_dim],
            act='leaky_relu',
            norm='batch_norm',
            dropout=0.1,
        )

        self.input_edge = MLP(
            [self.edge_input_dim, hidden_dim, self.pqc_dim],
            act='leaky_relu',
            norm='batch_norm',
            dropout=0.1,
        )

        self.qconvs = nn.ModuleDict()
        self.upds = nn.ModuleDict()
        self.norms = nn.ModuleDict()

        q_layer_fn = qgcn_enhance_layer_new_batched if self.new_agg else qgcn_enhance_layer_batched
        # number of trainable parameters of one PQC layer (target for the classical control)
        pqc_params = sum(int(torch.Size(shape).numel()) for shape in w_shapes.values())
        for i in range(self.hop_neighbor):
            if self.classical_control:
                self.qconvs[f"lay{i+1}"] = ClassicalStarLayer(
                    out_dim=self.pqc_out,
                    target_params=pqc_params,
                    feat_dim=self.pqc_dim,
                )
            else:
                qnode = qml.QNode(q_layer_fn, q_dev, interface="torch")
                self.qconvs[f"lay{i+1}"] = qml.qnn.TorchLayer(
                    qnode=qnode,
                    weight_shapes=w_shapes,
                    init_method=uniform_pi_init,
                )

            self.upds[f"lay{i+1}"] = MLP(
                [self.pqc_dim + self.pqc_out, hidden_dim, self.pqc_dim],
                act='leaky_relu',
                norm=None,
                dropout=0.1,
            )

            if self.norm == 'layer':
                self.norms[f"lay{i+1}"] = nn.LayerNorm(self.pqc_dim)
            elif self.norm == 'batch':
                self.norms[f"lay{i+1}"] = nn.BatchNorm1d(self.pqc_dim)
            else:
                self.norms[f"lay{i+1}"] = nn.Identity()

        self.graph_head = MLP(
            [self.final_dim, hidden_dim, hidden_dim, num_classes],
            act='leaky_relu',
            norm='batch_norm',
            dropout=0.1,
        )

    def sampling_neighbors(self, neighbor_ids, edge_ids):
        if neighbor_ids.numel() > self.max_neighbors:
            perm = torch.randperm(
                neighbor_ids.numel(), device=neighbor_ids.device
            )[:self.max_neighbors]
            neighbor_ids = neighbor_ids[perm]
            edge_ids = edge_ids[perm]
        return neighbor_ids, edge_ids

    def _star_slots(self, edge_index):
        """
        Star layout of every center (node with at least one incoming edge), without a
        Python loop over the nodes.

        Returns
          centers   [C]     center node ids, ascending
          slot_edge [C, K]  edge id sitting in each neighbor slot, -1 for an empty slot
          num_real  [C]     number of real neighbors of each center (<= K)

        Same result as visiting the centers one by one: neighbors keep their edge order;
        a center with more than K neighbors keeps K of them, drawn with torch.randperm,
        one call per such center in ascending center order (same random stream as the
        per-center version, so results for a given seed do not change).
        """
        K = self.max_neighbors
        dst = edge_index[:, 1].long()
        device = dst.device
        num_edges = dst.numel()
        if num_edges == 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, torch.empty((0, K), dtype=torch.long, device=device), empty

        order = torch.argsort(dst, stable=True)                       # edges grouped by center, edge order kept
        centers, degree = torch.unique_consecutive(dst[order], return_counts=True)
        start = torch.cumsum(degree, dim=0) - degree                  # first sorted position of each center
        row = torch.repeat_interleave(torch.arange(centers.numel(), device=device), degree)
        pos = torch.arange(num_edges, device=device) - start[row]     # rank of the edge inside its star

        slot_edge = torch.full((centers.numel(), K), -1, dtype=torch.long, device=device)
        keep = degree[row] <= K
        slot_edge[row[keep], pos[keep]] = order[keep]

        # Neighbor sampling: only the centers with more than K neighbors are visited.
        crowded = torch.nonzero(degree > K, as_tuple=False).view(-1).tolist()
        if crowded:
            degree_list, start_list = degree.tolist(), start.tolist()
            for c in crowded:
                perm = torch.randperm(degree_list[c], device=device)[:K]
                slot_edge[c] = order[start_list[c] + perm]

        return centers, slot_edge, degree.clamp(max=K)

    def _build_q_inputs_batch(self, node_features, edge_features, edge_index):
        """
        Build fixed-size inputs cho PQC (zero-padded).
        Mỗi center -> 1 sample [K edge rows ; 1 center row ; K neighbor rows], cùng flat_dim.
        """
        centers, slot_edge, _ = self._star_slots(edge_index)
        if centers.numel() == 0:
            return None, None

        src = edge_index[:, 0].long()
        valid = slot_edge >= 0
        safe = slot_edge.clamp(min=0)

        # One extra all-zero row at the end of each feature table stands for an empty slot.
        edge_table = torch.cat([edge_features.to(node_features.dtype),
                                node_features.new_zeros((1, edge_features.shape[1]))], dim=0)
        node_table = torch.cat([node_features, node_features.new_zeros((1, node_features.shape[1]))], dim=0)
        edge_idx = torch.where(valid, slot_edge, torch.full_like(slot_edge, edge_features.shape[0]))
        neigh_idx = torch.where(valid, src[safe], torch.full_like(slot_edge, node_features.shape[0]))

        q_inputs_batch = torch.cat(
            [
                edge_table[edge_idx],                    # [C, K, 2]
                node_features[centers].unsqueeze(1),     # [C, 1, 2]
                node_table[neigh_idx],                   # [C, K, 2]
            ],
            dim=1,
        ).reshape(centers.numel(), -1)                   # [C, (2K + 1) * 2]
        return q_inputs_batch, centers

    def _build_q_inputs_grouped(self, node_features, edge_features, edge_index):
        """
        Build inputs cho PQC, không padding.
        Các center được gom theo số neighbor thật k (1 <= k <= max_neighbors);
        mỗi nhóm là 1 batch [B_k, (2k + 1) * feat_dim] chạy mạch 2k + 1 qubit.

        Returns: list of (q_inputs_batch, center_ids), một phần tử cho mỗi k có mặt.
        """
        centers, slot_edge, num_real = self._star_slots(edge_index)
        src = edge_index[:, 0].long()

        groups = []
        for k in torch.unique(num_real).tolist():        # ascending k
            rows = torch.nonzero(num_real == k, as_tuple=False).view(-1)
            edge_ids = slot_edge[rows, :k]               # [B_k, k]
            q_inputs = torch.cat(
                [
                    edge_features[edge_ids],                     # [B_k, k, 2]
                    node_features[centers[rows]].unsqueeze(1),   # [B_k, 1, 2]
                    node_features[src[edge_ids]],                # [B_k, k, 2]
                ],
                dim=1,
            ).reshape(rows.numel(), -1)                  # [B_k, (2k + 1) * 2]
            groups.append((q_inputs, centers[rows]))
        return groups

    def encode_nodes(self, node_feat, edge_attr, edge_index):
        """
        Input MLPs + `hop_neighbor` quantum message-passing layers.
        Returns node embeddings [N, final_dim] (before any readout).
        """
        edge_index = edge_index.t().contiguous()
        device = node_feat.device

        node_features = self.input_node(node_feat.float())
        # node_features is the classical feature h and is never squashed; its encoding
        # angles are recomputed from h at every hop (node_angles).

        if edge_attr is None or not self.use_edge_attr:
            # No edge attribute: encoding angles are 0, so RY(0), RZ(0) leave every
            # edge qubit in |0>. The edge MLP is skipped (MLP(0) would not be 0).
            edge_features = torch.zeros(
                (edge_index.size(0), self.pqc_dim),
                device=device,
                dtype=node_features.dtype,
            )
        else:
            if edge_attr.ndim == 1:
                edge_attr = edge_attr.unsqueeze(-1)
            edge_features = self.input_edge(edge_attr.float())
            edge_features = input_process(edge_features)

        for i in range(self.hop_neighbor):
            q_layer = self.qconvs[f"lay{i+1}"]
            upd_layer = self.upds[f"lay{i+1}"]
            norm_layer = self.norms[f"lay{i+1}"]
            node_angles = input_process(node_features)  # encoding angles of h for this hop

            updates_node = torch.zeros_like(node_features)

            if self.no_pad or self.classical_control:
                # one batch per number of real neighbors, no padding
                groups = self._build_q_inputs_grouped(
                    node_features=node_angles,
                    edge_features=edge_features,
                    edge_index=edge_index,
                )
            else:
                # one zero-padded batch
                q_inputs_batch, center_ids = self._build_q_inputs_batch(
                    node_features=node_angles,
                    edge_features=edge_features,
                    edge_index=edge_index,
                )
                groups = [] if q_inputs_batch is None else [(q_inputs_batch, center_ids)]

            for q_inputs_batch, center_ids in groups:
                # output: [B, pqc_out]
                all_msgs = q_layer(q_inputs_batch)

                center_feat_batch = node_features[center_ids]            # [B, 2]
                upd_in = torch.cat([center_feat_batch, all_msgs], dim=1) # [B, 2 + pqc_out]
                updates = upd_layer(upd_in)                              # [B, 2]

                updates_node = updates_node.index_add(0, center_ids, updates)

            node_features = norm_layer(updates_node) + node_features

        return node_features

    def forward(self, node_feat, edge_attr, edge_index, batch):
        node_features = self.encode_nodes(node_feat, edge_attr, edge_index)

        graph_embedding = global_add_pool(node_features, batch)
        graph_embedding = F.relu(graph_embedding)

        logits = self.graph_head(graph_embedding)
        return logits


class QGNNNodeClassifier_Batched(QGNNGraphClassifier_Batched):
    """
    Node-level version of QGNNGraphClassifier_Batched: same input MLPs, same quantum
    message-passing layers (same constructor arguments, incl. new_agg / no_pad), but
    no graph pooling. The head is applied to every node -> logits [N, num_classes].
    """

    def forward(self, node_feat, edge_attr, edge_index, batch=None):
        node_features = self.encode_nodes(node_feat, edge_attr, edge_index)
        return self.graph_head(node_features)
