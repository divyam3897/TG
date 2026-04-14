import copy
import os
import pickle
from sklearn import metrics

import numpy as np
import torch
import pandas as pd
import torch.nn.functional as F
from torch import cuda
from lightly.data import SimCLRCollateFunction, SwaVCollateFunction

from data.utils import Mode
from dataloaders import FastDataLoader, InfiniteDataLoader
from methods.utils import prepare_data, forward_pass, plot_accuracy
from copy import deepcopy
import math

device = 'cuda' if cuda.is_available() else 'cpu'

def collate_fn_mimic(batch):
    codes = [item[0][0] for item in batch]
    types = [item[0][1] for item in batch]
    target = [item[1] for item in batch]
    if len(batch[0]) == 2:
        return [(codes, types), target]
    else:
        groupid = torch.cat([item[2] for item in batch], dim=0).unsqueeze(1)
        return [(codes, types), target, groupid]

def rev_min_max_func(x, arr):
    max_val = np.max(arr)
    min_val = np.min(arr)
    og_val = (x *(max_val - min_val)) + min_val
    return og_val


class BaseTrainer:
    def __init__(self, args, dataset, network, criterion, optimizer, scheduler):
        self.network = network
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler

        # Dataset settings
        self.train_dataset = dataset
        self.train_dataset.mode = Mode.TRAIN
        self.eval_dataset = copy.deepcopy(dataset)
        self.eval_dataset.mode = Mode.TEST_OOD
        self.num_classes = dataset.num_classes
        self.num_tasks = dataset.num_tasks
        if args.dataset == 'mimic':
            self.train_collate_fn = collate_fn_mimic
            self.eval_collate_fn = collate_fn_mimic
        elif args.method == 'simclr':
            if args.dataset == 'yearbook':
                self.train_collate_fn = SimCLRCollateFunction(
                    input_size=self.train_dataset.resolution,
                    vf_prob=0.5,
                    rr_prob=0.5
                )
            else:
                self.train_collate_fn = SimCLRCollateFunction(
                    input_size=self.train_dataset.resolution
                )
            self.eval_collate_fn = None
        elif args.method == 'swav':
            self.train_collate_fn = SwaVCollateFunction()
            self.eval_collate_fn = None
        else:
            self.train_collate_fn = None
            self.eval_collate_fn = None

        # Training hyperparameters
        self.args = args
        self.train_update_iter = args.train_update_iter
        self.lisa = args.lisa
        self.mixup = args.mixup
        self.cut_mix = args.cut_mix
        self.mix_alpha = args.mix_alpha
        self.mini_batch_size = args.mini_batch_size
        self.num_workers = args.num_workers
        self.base_trainer_str = self.get_base_trainer_str()
        self.time_counter = 0

        # Evaluation and metrics
        self.split_time = args.split_time
        self.eval_next_timesteps = args.eval_next_timesteps
        self.eval_worst_time = args.eval_worst_time
        self.task_accuracies = {}
        self.worst_time_accuracies = {}
        self.best_time_accuracies = {}
        self.eval_metric = self.args.eval_metric
        self.running_avg_params = None  # Stores the running sum of parameters
        self.model_count = 0  # Tracks the number of models averaged
        self.alpha_eval_history = {}  
        self.global_best_alpha = None
        self.prev_params = None
        self.curr_params = None

    def __str__(self):
        pass

    def get_base_trainer_str(self):
        base_trainer_str = f'train_update_iter={self.train_update_iter}-lr={self.args.lr}-' \
                                f'mini_batch_size={self.args.mini_batch_size}-seed={self.args.random_seed}'
        if self.args.lisa:
            base_trainer_str += f'-lisa-mix_alpha={self.mix_alpha}'
        elif self.mixup:
            base_trainer_str += f'-mixup-mix_alpha={self.mix_alpha}'
        if self.cut_mix:
            base_trainer_str += f'-cut_mix'
        base_trainer_str += f'-offline'
        return base_trainer_str

    def train_step(self, dataloader):
        self.network.train()
        loss_all = []

        for step, (x, y) in enumerate(dataloader):
            x, y = prepare_data(x, y, str(self.train_dataset))
            loss, logits, y = forward_pass(x, y, self.train_dataset, self.network, self.criterion, self.lisa, self.mixup,
                                           self.cut_mix, self.mix_alpha)
            loss_all.append(loss.item())
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if step == self.train_update_iter:
                if self.scheduler is not None:
                    self.scheduler.step()
                break

    def train_online(self):
        for i, t in enumerate(self.train_dataset.ENV[:-1]):
            if self.args.load_model and self.model_path_exists(t-1):
                self.load_model(t-1)
                self.train_dataset.update_current_timestamp(t)
                train_dataloader = InfiniteDataLoader(dataset=self.train_dataset, weights=None, batch_size=self.mini_batch_size,
                                                    num_workers=self.num_workers, collate_fn=self.train_collate_fn)
                print("Total samples in dataset:", len(self.train_dataset))
                print("Approx. number of batches per epoch:", len(self.train_dataset) // self.mini_batch_size)
                self.train_step(train_dataloader)
                self.save_model(t)
                if self.args.method in ['coral', 'groupdro', 'irm', 'erm']:
                    self.train_dataset.update_historical(i + 1, data_del=True)
                    
            else:
                self.train_dataset.update_current_timestamp(t)
                train_dataloader = InfiniteDataLoader(dataset=self.train_dataset, weights=None, batch_size=self.mini_batch_size,
                                                    num_workers=self.num_workers, collate_fn=self.train_collate_fn)
                self.train_step(train_dataloader)
                self.save_model(t)
                if self.args.method in ['coral', 'groupdro', 'irm', 'erm']:
                    self.train_dataset.update_historical(i + 1, data_del=True)

    def train_offline(self):
        if self.args.method in ['simclr', 'swav']:
            self.train_dataset.ssl_training = True
        for i, t in enumerate(self.train_dataset.ENV):
            if t < self.split_time:
                self.train_dataset.mode = Mode.TRAIN
                self.train_dataset.update_current_timestamp(t)
                self.train_dataset.update_historical(i + 1)
                self.train_dataset.mode = Mode.TEST_ID
                self.train_dataset.update_current_timestamp(t)
                self.train_dataset.update_historical(i + 1, data_del=True)
            elif t == self.split_time:
                self.train_dataset.mode = Mode.TRAIN
                self.train_dataset.update_current_timestamp(t)
                if self.args.method in ['simclr', 'swav']:
                    self.train_dataset.ssl_training = True
                train_id_dataloader = InfiniteDataLoader(dataset=self.train_dataset, weights=None,
                                                         batch_size=self.mini_batch_size,
                                                         num_workers=self.num_workers, collate_fn=self.train_collate_fn)
                if self.args.load_model:
                    self.load_model(t)
                else:
                    self.train_step(train_id_dataloader)
                    self.save_model(t)
                break

    def network_evaluation(self, test_time_dataloader):
        self.network.eval()
        pred_all = []
        y_all = []
        for _, sample in enumerate(test_time_dataloader):
            if len(sample) == 3:
                x, y, _ = sample
            else:
                x, y = sample
            x, y = prepare_data(x, y, str(self.eval_dataset))
            if self.args.regression and self.args.dataset == 'precipitation':
                y = y.to(torch.float)

            with torch.no_grad():
                logits_test = self.network(x)

                if self.args.dataset in ['drug']:
                    pred_test = logits_test.reshape(-1, )
                else:
                    pred_test = F.softmax(logits_test, dim=1).argmax(dim=1)

                pred_all = list(pred_all) + pred_test.detach().cpu().numpy().tolist()

                y_all = list(y_all) + y.cpu().numpy().tolist()

        if self.args.dataset == 'drug':
            from tdc import Evaluator
            evaluator = Evaluator(name='PCC')
            acc = evaluator(y_all, pred_all)
        elif self.args.regression:
            logits_test = np.array(logits_test.squeeze(1).detach().cpu().numpy())
            y = y.detach().cpu().numpy()

            if self.eval_metric == 'mae':
                acc = metrics.mean_absolute_error(y, logits_test)
            else:
                acc = metrics.mean_squared_error(y, logits_test, squared=False)
        else:
            pred_all = np.array(pred_all)
            y_all = np.array(y_all)
            if self.args.dataset == 'precipitation':
                y_all = y_all.squeeze()
            if self.args.dataset == 'precipitation' and self.eval_metric == 'f1':
                acc = metrics.f1_score(y_all, pred_all, average='macro')
            elif self.args.dataset == 'mimic' and self.args.prediction_type in ['mortality']:
                acc = metrics.roc_auc_score(y_all, pred_all)
            else:
                correct = (pred_all == y_all).sum().item()
                acc = correct / float(y_all.shape[0])

        self.network.train()

        return acc

    def evaluate_stream(self, start):
        self.network.eval()
        accs = []
        for i in range(start, min(start + self.eval_next_timesteps, len(self.eval_dataset.ENV))):
            test_time = self.eval_dataset.ENV[i]
            self.eval_dataset.update_current_timestamp(test_time)
            test_time_dataloader = FastDataLoader(dataset=self.eval_dataset, batch_size=self.mini_batch_size,
                                                  num_workers=self.num_workers, collate_fn=self.eval_collate_fn)
            acc = self.network_evaluation(test_time_dataloader)
            accs.append(acc)

        avg_acc = np.mean(accs)
        worst_acc = np.min(accs)
        best_acc = np.max(accs)

        print(
            f'current task is {start - 1}, eval next {self.eval_next_timesteps} timesteps, avg {self.eval_metric}'
            f' is {avg_acc}, worst {self.eval_metric} is {worst_acc}, best {self.eval_metric} is {best_acc}')
        print('current task is, all accs ', accs)
        self.network.train()

        return avg_acc, worst_acc, best_acc

    def _apply_eval_strategy(self, t):
        strategy = self.args.eval_strategy
        if strategy == 'latest':
            self.load_model(t)
        elif strategy == 'average':
            self.update_running_average(t)
        elif strategy == 'taylor':
            self.taylor_update(t)
        else:
            raise ValueError(f"Unknown eval_strategy '{strategy}' in per-step loop")

    def evaluate_online(self):
        strategy = self.args.eval_strategy

        if strategy == 'downscaling':
            self.evaluate_online_downscaling()
            return

        end = len(self.eval_dataset.ENV) - self.eval_next_timesteps
        for i, t in enumerate(self.eval_dataset.ENV[:end]):
            self._apply_eval_strategy(t)

            avg_acc, worst_acc, best_acc = self.evaluate_stream(i + 1)
            self.task_accuracies[t] = avg_acc
            self.worst_time_accuracies[t] = worst_acc
            self.best_time_accuracies[t] = best_acc
            print(f"[eval_strategy={strategy}] t={t}", self.task_accuracies, self.worst_time_accuracies, self.best_time_accuracies)
    
    
    def update_running_average(self, timestep):
        path = self.get_model_path(timestep)
        new_params = torch.load(path)

        if self.running_avg_params is None:
            self.running_avg_params = {k: v.clone() for k, v in new_params.items()}
        else:
            for k in self.running_avg_params.keys():
                self.running_avg_params[k] = (
                    self.running_avg_params[k] * self.model_count + new_params[k]
                ) / (self.model_count + 1)

        self.model_count += 1 
        self.network.load_state_dict(self.running_avg_params, strict=False)

    
    def taylor_update(self, timestep: int) -> bool:
        path = self.get_model_path(timestep)
       
        taylor_start_t = 3
        self.time_counter += 1
        if not os.path.exists(path):
            return False

        loaded_params = torch.load(path, map_location=device)
        if self.prev_params is not None and self.time_counter >= taylor_start_t:
            params_to_load = {}
            for k in loaded_params.keys():
                current_val = loaded_params[k].to(device).float()
                if k in self.prev_params:
                    prev_val = self.prev_params[k]
                    params_to_load[k] = current_val + (current_val - prev_val)
                else:
                    params_to_load[k] = current_val
        else:
            params_to_load = {k: v.clone().to(device).float()
                             for k, v in loaded_params.items()}

        self.prev_params = {k: v.clone().to(device).float()
                            for k, v in loaded_params.items()}
        self.network.load_state_dict(params_to_load, strict=False)
        self.curr_params = params_to_load
        return True

    @staticmethod
    def _scale_state_dict(state_dict, alpha):
        scaled = {}
        for k, v in state_dict.items():
            if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
                scaled[k] = v
            else:
                scaled[k] = alpha * v
        return scaled

    def evaluate_online_downscaling(self):
        use_grid = self.args.grid_search
        fixed_alpha = self.args.downscale_alpha
        end = len(self.eval_dataset.ENV) - self.eval_next_timesteps

        for i, t in enumerate(self.eval_dataset.ENV[:end]):
            self.load_model(t)

            if use_grid:
                _, best_model_state = self.grid_search_alpha(t, t)
                self.network.load_state_dict(best_model_state)
            else:
                scaled = self._scale_state_dict(self.network.state_dict(), fixed_alpha)
                self.network.load_state_dict(scaled, strict=True)

            avg_acc, worst_acc, best_acc = self.evaluate_stream(i + 1)

            self.task_accuracies[t] = avg_acc
            self.worst_time_accuracies[t] = worst_acc
            self.best_time_accuracies[t] = best_acc
            print(f"[eval_strategy=downscaling, alpha={'grid' if use_grid else fixed_alpha}] t={t}",
                  self.task_accuracies, self.worst_time_accuracies, self.best_time_accuracies)

    def grid_search_alpha(self, prev_t, current_t):
        alpha_values = np.concatenate([
            np.linspace(0.95, 1.0, 30)   
        ])
        best_alpha = None
        best_acc = float('-inf')
        best_model_state = None
        grid_search_results = []
        
        prev_model_state = copy.deepcopy(self.network.state_dict())
        
        for alpha in alpha_values:
            temp_model_state = {}
            for k, v in prev_model_state.items():
                if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
                    temp_model_state[k] = v
                else:
                    temp_model_state[k] = alpha * v

            self.network.load_state_dict(temp_model_state, strict=True)
            
            self.eval_dataset.update_current_timestamp(current_t)
            test_time_dataloader = FastDataLoader(
                dataset=self.eval_dataset,
                batch_size=self.mini_batch_size,
                num_workers=self.num_workers,
                collate_fn=self.eval_collate_fn
            )
            acc = self.network_evaluation(test_time_dataloader)
            
            grid_search_results.append({
                "timestamp": current_t,
                "alpha": alpha,
                "accuracy": acc
            })
            if alpha not in self.alpha_eval_history:
                self.alpha_eval_history[alpha] = []
            self.alpha_eval_history[alpha].append(acc)

            if acc > best_acc or (math.isclose(acc, best_acc, rel_tol=1e-6) and alpha > best_alpha):
                best_acc = acc
                best_alpha = alpha
                best_model_state = copy.deepcopy(temp_model_state)
        
        print(f'Best alpha for time {current_t}: {best_alpha} with accuracy {best_acc}')
        avg_per_alpha = {a: np.mean(accs) for a, accs in self.alpha_eval_history.items()}
        self.global_best_alpha = max(avg_per_alpha, key=avg_per_alpha.get)
        print(f'Best global alpha so far: {self.global_best_alpha}')

        dataset_dir = os.path.join(self.args.results_dir, self.args.dataset)
        os.makedirs(dataset_dir, exist_ok=True)

        save_path = os.path.join(dataset_dir, f"grid_search_{current_t}.csv")

        df = pd.DataFrame(grid_search_results)
        df.to_csv(save_path, index=False)

        print(f"Grid search results saved to {save_path}")

        return best_alpha, best_model_state

    def evaluate_offline(self):
        timesteps = self.eval_dataset.ENV
        acc_all = []
        for i, t in enumerate(timesteps):
            if t < self.split_time:
                self.eval_dataset.mode = Mode.TEST_ID
                self.eval_dataset.update_current_timestamp(t)
                self.eval_dataset.update_historical(i + 1, data_del=True)
            elif t == self.split_time:
                self.eval_dataset.mode = Mode.TEST_ID
                self.eval_dataset.update_current_timestamp(t)
                test_id_dataloader = FastDataLoader(dataset=self.eval_dataset,
                                                    batch_size=self.mini_batch_size,
                                                    num_workers=self.num_workers, collate_fn=self.eval_collate_fn)
                acc = self.network_evaluation(test_id_dataloader)
                print('ID accuracy:', acc)
            else:
                self.eval_dataset.mode = Mode.TEST_OOD
                self.eval_dataset.update_current_timestamp(t)
                test_ood_dataloader = FastDataLoader(dataset=self.eval_dataset,
                                                     batch_size=self.mini_batch_size,
                                                     num_workers=self.num_workers, collate_fn=self.eval_collate_fn)
                acc = self.network_evaluation(test_ood_dataloader)
                print(f'time is {t}, accuracy is {acc}')
                acc_all.append(acc)

        print('OOD avg accuracy:', np.mean(acc_all))
        print('OOD worst accuracy:', np.min(acc_all))
        print('all OOD accuracies', acc_all)

    def evaluate_offline_all_timesteps(self):
        timesteps = self.train_dataset.ENV
        acc_all = []
        for i, t in enumerate(timesteps):
            if t <= self.split_time:
                self.eval_dataset.mode = Mode.TEST_ID
                self.eval_dataset.update_current_timestamp(t)
                test_id_dataloader = FastDataLoader(dataset=self.eval_dataset,
                                                    batch_size=self.mini_batch_size,
                                                    num_workers=self.num_workers, collate_fn=self.eval_collate_fn)
                acc = self.network_evaluation(test_id_dataloader)
            else:
                self.eval_dataset.mode = Mode.TEST_OOD
                self.eval_dataset.update_current_timestamp(t)
                test_ood_dataloader = FastDataLoader(dataset=self.eval_dataset,
                                                     batch_size=self.mini_batch_size,
                                                     num_workers=self.num_workers, collate_fn=self.eval_collate_fn)
                acc = self.network_evaluation(test_ood_dataloader)
            print(f'time is {t}, accuracy is {acc}')
            acc_all.append(acc)

        print('All timesteps avg accuracy:', np.mean(acc_all))
        print('All timesteps worst accuracy:', np.min(acc_all))
        print('All timesteps accuracies', acc_all)

    def run_offline(self):
        # Train
        if self.args.method in ['agem', 'ewc', 'ft', 'si']:
            self.train_online()
        else:
            self.train_offline()
        # Evaluate
        if self.args.eval_all_timesteps:
            self.evaluate_offline_all_timesteps()
        else:
            self.evaluate_offline()

    def run_task_difficulty(self):
        timesteps = self.train_dataset.ENV
        acc_all = []
        for i, t in enumerate(timesteps):
            self.train_dataset.mode = Mode.TRAIN
            self.train_dataset.update_current_timestamp(t)
            if i < len(timesteps) - 1:
                self.train_dataset.update_historical(i + 1)
            else:
                train_id_dataloader = InfiniteDataLoader(dataset=self.train_dataset, weights=None,
                                                         batch_size=self.mini_batch_size,
                                                         num_workers=self.num_workers, collate_fn=self.train_collate_fn)
                if self.args.load_model:
                    self.load_model(t)
                else:
                    self.train_step(train_id_dataloader)
                    self.save_model(t)

        for i, t in enumerate(timesteps):
            self.eval_dataset.mode = Mode.TEST_ID
            self.eval_dataset.update_current_timestamp(t)
            test_ood_dataloader = FastDataLoader(dataset=self.eval_dataset,
                                                 batch_size=self.mini_batch_size,
                                                 num_workers=self.num_workers, collate_fn=self.eval_collate_fn)
            acc = self.network_evaluation(test_ood_dataloader)
            print(f'time is {t}, accuracy is {acc}')
            acc_all.append(acc)

        print('Avg timestep accuracy:', np.mean(acc_all))
        print('Worst timestep accuracy:', np.min(acc_all))
        print('All timestep accuracies', acc_all)

    def run_online(self):
        if not self.args.eval_only:
            self.train_online()
        self.evaluate_online()

    def run(self):
        torch.cuda.empty_cache()
        import time
        start_time = time.time()
        if self.args.difficulty:
            self.run_task_difficulty()
        self.run_online()
        self.save()
        print('run time:', time.time() - start_time)

    def get_model_path(self, timestep):
        model_str = f'{str(self.train_dataset)}_{str(self)}_time={timestep}'
        path = os.path.join(self.args.log_dir, model_str)
        return path

    def model_path_exists(self, timestep):
        return os.path.exists(self.get_model_path(timestep))

    def save_model(self, timestep):
        path = self.get_model_path(timestep)
        torch.save(self.network.state_dict(), path)

    def load_model(self, timestep):
        path = self.get_model_path(timestep)
        print(f"Loading model from {path}")
        self.network.load_state_dict(torch.load(path), strict=False)

    def _results_path(self):
        strategy = self.args.eval_strategy
        base_dir = os.path.dirname(self.results_file)
        strategy_dir = os.path.join(base_dir, strategy)
        os.makedirs(strategy_dir, exist_ok=True)
        return os.path.join(strategy_dir, os.path.basename(self.results_file))

    def save(self) -> None:
        strategy = self.args.eval_strategy
        results_path = self._results_path()

        print('avg worst time accuracy:', np.mean(list(self.worst_time_accuracies.values())))
        print('avg task accuracy:', np.mean(list(self.task_accuracies.values())))
        print('avg best time accuracy:', np.mean(list(self.best_time_accuracies.values())))

        metrics = [self.worst_time_accuracies, self.task_accuracies, self.best_time_accuracies]
        pickle.dump(metrics, open(results_path[:-4], 'wb'))

        print(f"Results saved to {results_path[:-4]} (strategy={strategy})")

        plot_title1 = f'{str(self)}-{strategy}-worst_time'
        plot_title2 = f'{str(self)}-{strategy}-avg_time'
        plot_accuracy(title=plot_title1, tasks=np.array(list(self.worst_time_accuracies.keys())),
                      accuracies=list(self.worst_time_accuracies.values()), save_path=f'{results_path[:-4]}.png')
        plot_accuracy(title=plot_title2, tasks=np.array(list(self.task_accuracies.keys())),
                      accuracies=list(self.task_accuracies.values()), save_path=f'{results_path[:-4]}.png')
