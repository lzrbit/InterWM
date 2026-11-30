import torch
from torch import nn
import torch.nn.functional as F
from .agent_encoder import *
from .map_encoder import *
from .agent_decoder_AB import *
from .interact_encoder import *

class Score(nn.Module):
    def __init__(self):
        super(Score, self).__init__()
        self.reduce = nn.Sequential(nn.Dropout(0.1), nn.Linear(512, 256), nn.ELU())
        self.decode = nn.Sequential(nn.Dropout(0.1), nn.Linear(512, 128), nn.ELU(), nn.Linear(128, 1))

    def forward(self, map_feature, agent_agent, agent_map):
        # pooling
        map_feature = map_feature.view(map_feature.shape[0], -1, map_feature.shape[-1])
        map_feature = torch.max(map_feature, dim=1)[0]
        agent_agent = torch.max(agent_agent, dim=1)[0]
        agent_map = torch.max(agent_map, dim=2)[0]

        feature = torch.cat([map_feature, agent_agent], dim=-1)
        feature = self.reduce(feature.detach())
        feature = torch.cat([feature.unsqueeze(1).repeat(1, 3, 1), agent_map.detach()], dim=-1)
        scores = self.decode(feature).squeeze(-1)
        return scores


# Build predictor
class Predictor(nn.Module):
    def __init__(self, future_steps, args):
        super(Predictor, self).__init__()
        self.args = args
        self._future_steps = future_steps

        # agent layer
        self.vehicle_net = AgentEncoder()
        self.pedestrian_net = AgentEncoder()
        self.cyclist_net = AgentEncoder()

        # map layer
        self.lane_net = LaneEncoder()
        self.crosswalk_net = CrosswalkEncoder()
        
        # attention layers
        self.agent_map = Agent2Map()
        self.agent_agent = Agent2Agent()

        self.predict = InteractiveDynamicsDecoder(args, self._future_steps)
        self.score = Score()
        # ego future encoder
        self.ego_future = EgoFutureEncoder()

    def forward(self, ego, neighbors, map_lanes, map_crosswalks, 
                ego_future_control, 
                ground_truth_sur, ground_truth_ego,
                anneal_prob,
                log_path_test_AB,epoch,batch_idx,
                prediction_assist=None):
        # ego:  B, T, F=8,
        # ego_state = np.array([sdc_state.center_x, sdc_state.center_y, sdc_state.heading, sdc_state.velocity_x, 
        #               sdc_state.velocity_y, sdc_state.length, sdc_state.width, sdc_state.height])
        # neighbors, B, N, T, F=9
        # np.array([neighbor_state.center_x, neighbor_state.center_y, neighbor_state.heading, neighbor_state.velocity_x, 
        #                                                        neighbor_state.velocity_y, neighbor_state.length, neighbor_state.width, neighbor_state.height, neighbor_type])
        # map_lanes, B, N+1, 6, 100, 17
        # 6 lanes, each lane with 100 waypoints


        '''
        Map point 17 attributes
        self_point (x, y, h), left_boundary_point (x, y, h), right_boundary_pont (x, y, h), speed limit (float),
        self_type (int), left_boundary_type (int), right_boundary_type (int), traffic light (int), stop_point (bool), interpolating (bool), stop_sign (bool)
        '''
         
        # map_crosswalks, B, N+1, 4, 100, 3
        # 4 map_crosswalks, each lane with 100 max waypoints
        # polyline_x, polyline_y, polyline_heading
        # ref_line_info,  B, 1200, 5   is ego vehicle ref path 
        # [tx, ty, tyaw, tc] +  # red light or # crosswalk
        # ground_truth, B, N+1, T, 5

        # ground_truth_sur : 32, 10, 50, 4

        # actors: B, 256   only with the last temporal dim
        ego_actor = self.vehicle_net(ego)

        #  vehicles  B, 10, 256
        vehicles = torch.stack([self.vehicle_net(neighbors[:, i]) for i in range(10)], dim=1) 
        pedestrians = torch.stack([self.pedestrian_net(neighbors[:, i]) for i in range(10)], dim=1) 
        cyclists = torch.stack([self.cyclist_net(neighbors[:, i]) for i in range(10)], dim=1)
        neighbor_actors = torch.where(neighbors[:, :, -1, -1].unsqueeze(2)==2, pedestrians, vehicles)
        neighbor_actors = torch.where(neighbors[:, :, -1, -1].unsqueeze(2)==3, cyclists, neighbor_actors)
        # neighbor_actors  B, 10, 256
        # actors,  B, 11, 256
        actors = torch.cat([ego_actor.unsqueeze(1), neighbor_actors], dim=1)
        # actor_mask: B, 11
        actor_mask = torch.eq(torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1), 0)[:, :, -1, -1]

        # maps
        lane_feature = self.lane_net(map_lanes) # B, N+1, 6, 100, 256
        crosswalk_feature = self.crosswalk_net(map_crosswalks)  # B, N+1, 4, 100, 256
        lane_mask = torch.eq(map_lanes, 0)[:, :, :, 0, 0]
        crosswalk_mask = torch.eq(map_crosswalks, 0)[:, :, :, 0, 0]
        map_mask = torch.cat([lane_mask, crosswalk_mask], dim=2)  # B, 11, (4+6)
        map_mask[:, :, 0] = False # prevent nan
        

        # actors： B, 11, 256
        # actor to actor : B, 11, 256
        agent_agent = self.agent_agent(actors, actor_mask)
        
        # map to actor
        map_feature = []
        agent_map = []
        for i in range(actors.shape[1]):   # shape[1] = 10 + 1
            output = self.agent_map(agent_agent[:, i], lane_feature[:, i], crosswalk_feature[:, i], map_mask[:, i])
            map_feature.append(output[0])
            agent_map.append(output[1])

        map_feature = torch.stack(map_feature, dim=1)  # B, 11, (4+6), 256
        agent_map = torch.stack(agent_map, dim=2)      #  B, 3, 11 , 256

        # agent_map:  B, 3, 11, 256   (3 is the number of modes)
        # agent_agent: B, 11, 256
        # neighbors: B, 10, 20, 9
        # neighbors[:, :, -1] is the current state of every surrounding agent
    
        predictions, predictions_dynamic, (output_A, output_B) = self.predict(agent_map[:, :, :],   # N + 1
                                                                                agent_agent[:, :],  # N + 1
                                                                                ego.unsqueeze(1)[:, :, -1],
                                                                                neighbors[:, :, -1], 
                                                                                ego_future_control,
                                                                                ground_truth_sur,
                                                                                ground_truth_ego,
                                                                                anneal_prob,
                                                                                log_path_test_AB,
                                                                                epoch,batch_idx,
                                                                                prediction_assist)

        scores = self.score(map_feature, agent_agent, agent_map)
        # predictions: surrounding-agent trajectories rolled out with the learned (A, B) dynamics
        # predictions_dynamic: trajectories from the fixed kinematic part of A only
        # scores: multi-modal confidence logits
        # (output_A, output_B): per-step interaction dynamics matrices
        return predictions, scores, predictions_dynamic, (output_A, output_B)
