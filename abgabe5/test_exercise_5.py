from typing import List, Dict, Callable, Tuple
from matplotlib.lines import Line2D
import gymnasium as gym
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import inspect
import random
import os

GREEN_CHECK = "\033[92m\u2714\033[0m"
RED_CROSS = "\033[91m\u2718\033[0m"
YELLOW_EXCLAMATION = "\033[93m\u26A0\033[0m"
BLUE_INFO = "\033[94mℹ\033[0m"


# Helper methods
def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def _reset_seed() -> None:
    np.random.seed(None)
    random.seed(None)
    os.environ["PYTHONHASHSEED"] = "random"

def _fill_lists_with_mean(list_of_lists: List[List[float]]) -> Tuple[np.ndarray, List[int]]:
    max_length = max(len(lst) for lst in list_of_lists)
    means = [sum(lst[i] for lst in list_of_lists if i < len(lst)) / sum(1 for lst in list_of_lists if i < len(lst)) if sum(1 for lst in list_of_lists if i < len(lst)) != 0 else 0 for i in range(max_length)]
    filled_indices = []
    filled_list_of_lists = []
    for i, lst in enumerate(list_of_lists):
        if len(lst) < max_length:
            filled_indices.append(len(lst))
        filled_list_of_lists.append(lst + [means[j] for j in range(len(lst), max_length)])
    return np.array(filled_list_of_lists), filled_indices


def test_task_5_1(*args):
    """
    This function is used to test the implementation of task 5.1.
    Since this task is not really testable, it will tell you that we will give you feedback once we have looked over your code.
    Make sure you look at the Notebook on StudIp provided by Marcel. If you have any questions on this, feel free to ask or write a mail.
    """
    print(f"{BLUE_INFO} This task is not really testable. So we will let you know if you have implemented the function correctly when we have looked over your code. \n{BLUE_INFO} Make sure you look at the Notebook on StudIp provided by Marcel. If you have any questions on this, feel free to ask or write a mail.")
    
    
def test_task_5_2(*args):
    """
    This function is used to test the implementation of task 5.2.
    Since this task is not really testable, it will tell you that we will give you feedback once we have looked over your code.
    """
    print(f"{BLUE_INFO} This task is not really testable. So we will let you know if you have implemented the function correctly when we have looked over your code.")
    

def test_task_5_3(train_method: Callable, kwargs: Dict, n_seeds: int = 10, y_name: str = 'value') -> None:
    """
    This function is used to test the implementation of task 5.3.
    In general this task is not really testable, we will give you feedback once we have looked over your code. But you can run this method to get insights into the
    performance of your code with different seeds and how hyperparameters affect your implementation by changing them and rerunning this method.
    
    To make your implementation 100% not random, your provided method must have the parameter 'seed'. Also every time you reset your environment,
    you should set its seed to the provided seed. Here is an example of how you can do this:
    
        1.  ...
        2.  observation, info = environment.reset(seed=seed)
        3.  ...
        
    Furthermore you should not use the method 'env.action_space.sample()' to get a random action regarding exploration. Instead you should use:

        7.  ...
        8.  action = np.random.randint(self.env.action_space.n)
        9.  ...
    
    This is because the Gymnasium library does not provide a way to get a seeded random action :( 
    You should also make sure your training method returns the data your want to be plotted (in this case probably the fitness values of your agent).
    When you follow these instructions, you should have the same results every time you run your method with the same seed (when hyperparameters stay the same).
    If your implementation is a class, you can write a wrapper method that first creates the agent and then runs its train method, like in this example:

        10. ...
        11. def wrapper(seed: int):
        12.    agent = Agent()
        13.    return agent.train(seed) # The agent.train method returns the fitness values for the plot
        14. ...
        15. test_task_5_3(wrapper, {'hyperparameter': 'value'})
        16. ...
    
    Args:
        evolution_method (Callable): The method that should be tested.
        evo_kwargs (Dict): The keyword arguments that should be passed to the evolution_method.
        n_seeds (int, optional): The number of seeds that should be used for testing. Defaults to 10.
        y_name (str, optional): The name of the y-axis in the plot. Defaults to 'value'.
        
    Returns:
        None
    """
    assert callable(train_method), f"Expected a function, but got {type(train_method)}"
    assert isinstance(kwargs, dict), f"Expected a dictionary, but got {type(kwargs)}"
    assert isinstance(n_seeds, int), f"Expected an integer value, but got {type(n_seeds)}"
    assert isinstance(y_name, str), f"Expected a string value, but got {type(y_name)}"
    assert 'seed' in inspect.signature(train_method).parameters, "evolution_method should expect the argument 'seed'. Also make sure to set this seed when reseting your environment in your methoda and when choosing a random action."
    
    # Get colors
    colors = [mcolors.hsv_to_rgb((i/n_seeds, 1, 1)) for i in range(n_seeds)]
    random.seed(314159265359)
    random.shuffle(colors)
    random.seed(None)

    collected_data = []
    
    # Run the provided method with different seeds
    for seed in range(n_seeds):
        print(f"{BLUE_INFO} Running provided method with seed={seed}")
        _set_seed(seed)
        kwargs['seed'] = seed
        collected_data.append(train_method(**kwargs))
        
    _reset_seed()
    
    # Check the provided data
    if len(collected_data) == 0:
        print(f"{RED_CROSS} The provided method did not return any data.")
        return
    else:
        for data in collected_data:
            if not isinstance(data, list):
                print(f"{RED_CROSS} The provided method should return a list of data. But got {type(data)}")
                return
            if not all(isinstance(val, (int, float)) for val in data):
                print(f"{RED_CROSS} The provided method should return a list of numbers. But got {type(data[0])}")
                return
            if data == None or len(data) == 0:
                print(f"{RED_CROSS} The provided method returned an empty list.")
                return

    # Plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    for i, data in enumerate(collected_data):
        ax1.plot(data, color=colors[i], label=f'Seed {i}')
    ax1.set_title('Trainingcurves for different seeds')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel(y_name)
    ax1.legend()

    collected_data, filled_indices = _fill_lists_with_mean(collected_data)
    
    mean_ls = np.mean(collected_data, axis=0)
    std_ls = np.std(collected_data, axis=0)
    ax2.plot(mean_ls, label='Mean')
    ax2.fill_between(range(len(mean_ls)), mean_ls-std_ls, mean_ls+std_ls, alpha=0.2)

    for end_index in filled_indices:
        ax2.axvline(x=end_index, color='gray', linestyle='--')

    ax2.set_title('Mean and Standard Deviation for different seeds')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel(y_name)
    ax2.legend()

    # Adding the legend entry for the dashed lines
    custom_legend = [Line2D([0], [0], color='gray', linestyle='--', label='Run ended & extended with means')]
    ax2.legend(handles=ax2.get_legend().legendHandles + custom_legend)

    plt.tight_layout()
    plt.show()
