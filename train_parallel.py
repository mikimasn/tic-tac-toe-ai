from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import torch.nn.functional as F
import time
import random
import os
import numpy as np

from Engine import MCTSForest, MCTSTicTacToe, Tournament
from Model import PolicyNet

BUFFER_SIZE = 500000
BATCH_SIZE = 1024
NUM_PRODUCERS = 4
NUM_ITERS = 200
GAMES_PER_PRODUCER = 128
TOURNAMENT_GAMES = 15
REPETITION_FACTOR = 1
SAVE_PATH = "checkpoint13/"
LOAD_FROM_CHECKPOINT = None
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')

class SharedReplayBuffer:
    def __init__(self, capacity, model:nn.Module):
        self.capacity = capacity
        self.data_tensor = torch.zeros((capacity, 3,9,9)).share_memory_()
        self.target_tensor = torch.zeros((capacity, 1)).share_memory_()
        self.prop_tensor = torch.zeros((capacity,9,9)).share_memory_()
        self.pos = mp.Value('i', 0)
        self.size = mp.Value('i', 0)
        self.lock = mp.Lock()
        self.model_lock = mp.Lock()
        self.model = model.share_memory()
        self.training_iters = mp.Value('i', 0)
        self.producer_committed = mp.Value('i', 0)
    def increase_producers(self):
        with self.lock:
            self.producer_committed.value += 1
    def committed_producers(self):
        with self.lock:
            return self.producer_committed.value
    def clear_committed(self):
        with self.lock:
            self.producer_committed.value = 0
    def get_model_copy(self):
        with self.model_lock:
            return deepcopy(self.model)
    def sample(self, batch_size):
        with self.lock:
            current_size = self.size.value

            if current_size < batch_size:
                return None, None, None

            indices = torch.randint(0, current_size, (batch_size,))
            return self.data_tensor[indices], self.target_tensor[indices], self.prop_tensor[indices]
    def bump_iter(self):
        with self.lock:
            self.training_iters.value += 1
    def get_data(self, startidx, size):
        with self.lock:
            return self.data_tensor[startidx:startidx+size], self.target_tensor[startidx: startidx+size], self.prop_tensor[startidx: startidx+size]
    def clear(self, amount: int = -1):
        with self.lock:
            if amount == -1:
                amount = self.size.value
            self.size.value -= amount
            self.size.value = max(0,self.size.value)
            self.pos.value = self.size.value
            self.data_tensor.copy_(torch.roll(self.data_tensor, -amount, dims=0))
            self.prop_tensor.copy_(torch.roll(self.prop_tensor, -amount, dims=0))
            self.target_tensor.copy_(torch.roll(self.target_tensor, -amount, dims=0))
    def add_batch(self, data_list: list[torch.Tensor], target_list: list[torch.Tensor], prop_list: list[torch.Tensor]):
        amount = len(data_list)
        if amount == 0:
            return

        data_batch = torch.stack(data_list)
        prop_batch = torch.stack(prop_list)

        target_batch = torch.stack(target_list).view(amount, 1).float()

        with self.lock:
            if amount > self.capacity:
                data_batch = data_batch[-self.capacity:]
                prop_batch = prop_batch[-self.capacity:]
                target_batch = target_batch[-self.capacity:]
                amount = self.capacity

            start_idx = self.pos.value
            end_idx = start_idx + amount

            if end_idx <= self.capacity:
                self.data_tensor[start_idx:end_idx] = data_batch
                self.target_tensor[start_idx:end_idx] = target_batch
                self.prop_tensor[start_idx:end_idx] = prop_batch
            else:
                part1_size = self.capacity - start_idx
                part2_size = amount - part1_size

                self.data_tensor[start_idx:self.capacity] = data_batch[:part1_size]
                self.target_tensor[start_idx:self.capacity] = target_batch[:part1_size]
                self.prop_tensor[start_idx:self.capacity] = prop_batch[:part1_size]

                self.data_tensor[:part2_size] = data_batch[part1_size:]
                self.target_tensor[:part2_size] = target_batch[part1_size:]
                self.prop_tensor[:part2_size] = prop_batch[part1_size:]

            self.pos.value = end_idx % self.capacity
            self.size.value = min(self.capacity, self.size.value + amount)
    def __len__(self):
        with self.lock:
            return self.size.value
def producer_process(rank, buffer: SharedReplayBuffer, stop_event):
    torch.set_float32_matmul_precision('high')
    pid = os.getpid()
    print(f"Producer {rank} (PID: {pid}) started.")
    random.seed(rank)
    np.random.seed(rank)
    torch.manual_seed(rank)

    while not stop_event.is_set():
        compiled_model = torch.compile(buffer.get_model_copy().to(DEVICE), mode="max-autotune")
        compiled_model.eval()
        forest = MCTSForest(compiled_model,DEVICE,shards=1)
        training_temp = 2
        if buffer.training_iters.value < 5:
            cpuct = 2
        else:
            cpuct = 1
        if 8 > buffer.training_iters.value > 0:
            training_temp /= buffer.training_iters.value / 4
        elif buffer.training_iters.value > 8:
            training_temp = 1
        for _ in range(GAMES_PER_PRODUCER):
            forest.add_game(MCTSTicTacToe(compiled_model,DEVICE,forest,training_mode=True, epsilon=0.25, cpuct=cpuct, training_data_temp= training_temp, posteval_temp=training_temp/1.3))
        local_counter = 1
        while not forest.are_all_finished():
            forest.execute_iterations(NUM_ITERS)
            forest.step_forward(training_temp if local_counter < 30 else 0)
            print(f"Producer {rank} executed move {local_counter}")
            local_counter += 1
        data_list, target_list, prop_list = [], [], []
        for game in forest.games:
            samples = game.get_training_data()
            for sample in samples:
                board, pi, value = sample[0], sample[1], sample[2]

                for k in range(4):
                    b_rot = torch.rot90(board, k, dims=[1, 2])
                    p_rot = torch.rot90(pi, k, dims=[0, 1])
                    data_list.append(b_rot)
                    target_list.append(value)
                    prop_list.append(p_rot)

                    b_flip = torch.flip(b_rot, dims=[2])
                    p_flip = torch.flip(p_rot, dims=[1])
                    data_list.append(b_flip)
                    target_list.append(value)
                    prop_list.append(p_flip)
        buffer.add_batch(data_list, target_list, prop_list)
        print(f"Producer {rank} committed {len(data_list)} samples")
        buffer.increase_producers()



def consumer_process(buffer:SharedReplayBuffer, stop_event, load_path):
    torch.set_float32_matmul_precision('high')
    print("Learner started.")
    model = buffer.get_model_copy().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-3)
    step = 0
    best_model = PolicyNet(num_blocks=8).to(DEVICE)
    if load_path is not None:
        load_dict = torch.load(load_path)
        best_model.load_state_dict(load_dict["model"])
        optimizer.load_state_dict(load_dict["optimizer"])
        step = load_dict["step"]
    while not stop_event.is_set():
        value_loss_sum, policy_loss_sum = 0, 0
        num = buffer.committed_producers()

        if num < NUM_PRODUCERS:
            time.sleep(10)  # Wait for buffer to fill
            continue
        buffer.clear_committed()
        print(f"[Learner] Step {step} validating model against old data")
        num_of_samples = len(buffer)
        model.eval()
        for i in range(0,num_of_samples,BATCH_SIZE):
            data, target, prop_target = buffer.get_data(i, min(BATCH_SIZE, num_of_samples - i))
            data, target, prop_target = data.to(DEVICE), target.to(DEVICE), prop_target.to(DEVICE)
            with torch.no_grad():
                p, v = model(data)
                p = p.reshape(-1, 9, 9)
                p[data[:, 2, :, :] == 0] = -1e9
                log_probs = F.log_softmax(p.reshape(-1, 81), dim=1)
                prop_target = prop_target.reshape(-1, 81)
                value_loss, policy_loss = F.mse_loss(target, v), -(prop_target * log_probs).sum(dim=1).mean()
                value_loss_sum += value_loss.item() * len(data)
                policy_loss_sum += policy_loss.item() * len(data)
        print(f"Step {step} valid losses: Policy loss {policy_loss_sum/num_of_samples}, Value loss {value_loss_sum/num_of_samples}")
        policy_loss_sum, value_loss_sum = 0, 0
        model.train()
        counter = 0
        for i in range((num_of_samples//BATCH_SIZE) * REPETITION_FACTOR):
            data, target, prop_target = buffer.sample(BATCH_SIZE)
            data, target, prop_target = data.to(DEVICE), target.to(DEVICE), prop_target.to(DEVICE)
            counter+=1
            optimizer.zero_grad()
            p, v = model(data)
            p = p.reshape(-1,9,9)
            p[data[:,2,:,:]==0] = -1e9
            log_probs = F.log_softmax(p.reshape(-1,81),dim=1)
            prop_target = prop_target.reshape(-1,81)
            value_loss, policy_loss = F.mse_loss(target, v), -(prop_target*log_probs).sum(dim=1).mean()
            loss = value_loss + policy_loss
            loss.backward()
            optimizer.step()
            value_loss_sum += value_loss.item()
            policy_loss_sum += policy_loss.item()
        step += 1
        with buffer.model_lock:
            buffer.model.load_state_dict(model.state_dict())

        print(f"[Learner] Step {step} | Value Loss: {value_loss_sum / counter} | Policy Loss: {policy_loss_sum / counter} | Buffer Size: {buffer.size.value}")
        buffer.clear(amount=num_of_samples)
        buffer.bump_iter()
        if step%20==0:
            checkpoint = {
                    'step': step,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict()
            }
            os.makedirs(SAVE_PATH, exist_ok=True)
            torch.save(checkpoint, os.path.join(SAVE_PATH, f"step_{step}.pt"))
        if step%40 == 0:
            oldmodel_traced = torch.compile(best_model.to(DEVICE), mode="max-autotune")
            newmodel_traced = torch.compile(deepcopy(model).to(DEVICE), mode="max-autotune")
            newmodel_traced.eval()
            oldmodel_traced.eval()
            tournament = Tournament(newmodel_traced,oldmodel_traced,DEVICE)
            result = tournament.play(TOURNAMENT_GAMES,NUM_ITERS)
            result = np.array(result)
            wins = np.sum(result==1)
            print(f"Tournament results {wins} / {TOURNAMENT_GAMES*2} (lost: {np.sum(result==-1)}): {wins/(TOURNAMENT_GAMES*2)}")
            if wins/(TOURNAMENT_GAMES*2) >= 0.55:
                best_model = deepcopy(model)

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    torch.set_float32_matmul_precision('high')
    model = PolicyNet(num_blocks=8)  # Share completed weights on CPU.
    if LOAD_FROM_CHECKPOINT is not None:
        model.load_state_dict(torch.load(LOAD_FROM_CHECKPOINT)["model"])
    shared_buffer = SharedReplayBuffer(BUFFER_SIZE,model)
    if LOAD_FROM_CHECKPOINT is not None:
        shared_buffer.training_iters.value = torch.load(LOAD_FROM_CHECKPOINT)["step"]
    stop_event = mp.Event()

    processes = []

    p_learner = mp.Process(target=consumer_process, args=(shared_buffer, stop_event, LOAD_FROM_CHECKPOINT))
    p_learner.start()
    processes.append(p_learner)

    for rank in range(NUM_PRODUCERS):
        p = mp.Process(target=producer_process, args=(rank, shared_buffer, stop_event))
        p.start()
        processes.append(p)

    try:
        while True:
            time.sleep(100)
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        stop_event.set()
        for p in processes:
            p.join()
        print("All processes stopped.")
