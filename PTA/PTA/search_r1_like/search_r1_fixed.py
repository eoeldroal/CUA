import os

from verl.utils.dataset.rl_dataset import RLHFDataset


SEARCH_R1_AGENT_NAME = os.environ.get("SEARCH_R1_AGENT_NAME", "skd_agent")


class CustomRLHFDataset(RLHFDataset):
    def __getitem__(self, item):
        row_dict = super().__getitem__(item)
        row_dict["agent_name"] = SEARCH_R1_AGENT_NAME
        return row_dict
