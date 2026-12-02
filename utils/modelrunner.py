import os
import sys
import torch
from utils.utils import instantiate_from_config
from models.bif import BIF

def modelrunner(ckpt_path):
    """Load a BIF checkpoint together with its saved experiment configuration."""
    checkpoint = torch.load(ckpt_path)
    
    opt = checkpoint["opt"]

    opt.device = "cuda"

    # test / train
    model = BIF.load_from_checkpoint(ckpt_path)
    model.eval()

    # resume_from_path
    # model = instantiate_from_config(opt.model_config)

    return model, opt
