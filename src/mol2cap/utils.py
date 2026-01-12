from argparse import Namespace


def set_nested_attr(obj, key, value):
    if isinstance(value, dict):
        if not hasattr(obj, key):
            setattr(obj, key, Namespace())

        for subkey in value:
            set_nested_attr(getattr(obj, key), subkey, value[subkey])
    else:
        setattr(obj, key, value)


def print_model_params(model):
    """
    Prints the total, trainable, and non-trainable parameters of a PyTorch model.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    print(f"Model Parameter Summary")
    print(f"    Total Parameters:         {total_params:,}")
    print(f"    Trainable Parameters:     {trainable_params:,}")
    print(f"    Non-Trainable Parameters: {non_trainable_params:,}")

    for name, submodule in model.named_children():
        sub_params = sum(p.numel() for p in submodule.parameters())
        sub_trainable = sum(
            p.numel() for p in submodule.parameters() if p.requires_grad
        )
        print(f"    - {name}: {sub_params:,} (Trainable: {sub_trainable:,})")
