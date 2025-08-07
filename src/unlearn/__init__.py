# src/unlearn/__init__.py

from .FT import FT, Relearn
from .GA import GA, GA_FT, NPO_FT, SimNPO_FT
from .meta_simnpo import MetaSimNPOUnlearner # ADD THIS LINE: Import MetaSimNPOUnlearner
from .RMU import  RMUUnlearner

def get_unlearn_method(name,
                       model=None, # 新增
                       optimizer=None, # 新增
                       train_dataloader=None, # 新增
                       eval_dataloader=None, # 新增
                       accelerator=None, # 新增
                       *args,
                       **kwargs):
    if name == "FT":
        unlearner = FT(*args, **kwargs)
    elif name == "Relearn":
        unlearner = Relearn(*args, **kwargs)

    elif name == "GA":
        unlearner = GA(*args, **kwargs)
    elif name == "GA+FT":
        unlearner = GA_FT(*args, **kwargs)

    elif name == "NPO+FT":
        unlearner = NPO_FT(if_kl=True, *args, **kwargs)
    elif name == "SimNPO+FT":
        unlearner = SimNPO_FT(if_kl=True, *args, **kwargs)

    # ADD THIS BLOCK: Support for MetaSimNPO
    elif name == "MetaSimNPO":
        unlearner = MetaSimNPOUnlearner(
            model=model,
            optimizer=optimizer,
            train_dataloader=train_dataloader,
            eval_dataloader=eval_dataloader,
            accelerator=accelerator,
            **kwargs # Pass all other keyword arguments
        )

    elif name == "RMU":
        unlearner = RMUUnlearner(**kwargs)

    else:
        raise ValueError("No unlearning method")

    return unlearner