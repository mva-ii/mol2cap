import os
from argparse import Namespace

import kagglehub  # type: ignore
import wandb  # type: ignore
from huggingface_hub import whoami  # type: ignore


def check_service_logins():
    """
    Check if user is logged in to wandb, kaggle, and hugging face.
    Raises an error if any service is not logged in.
    """
    errors = []

    # Check WandB
    try:
        wandb_api_key = os.environ.get("WANDB_API_KEY")
        if not wandb_api_key:
            # Try to get from wandb config file
            try:
                import wandb.api

                wandb_api_key = wandb.api.api_key
            except Exception:
                pass

        if not wandb_api_key:
            errors.append(
                "WandB: Not logged in. Run 'wandb login' or set WANDB_API_KEY environment variable."
            )
        else:
            print("✓ WandB: Logged in")
    except Exception as e:
        errors.append(f"WandB: Error checking login status - {str(e)}")

    # Check Kaggle
    try:
        kaggle_username = os.environ.get("KAGGLE_USERNAME")
        kaggle_key = os.environ.get("KAGGLE_KEY")

        # Check for kaggle credentials file
        from pathlib import Path

        kaggle_creds_file = Path.home() / ".kaggle" / "kaggle.json"
        has_kaggle_creds_file = kaggle_creds_file.exists()

        if (kaggle_username and kaggle_key) or has_kaggle_creds_file:
            print("✓ Kaggle: Logged in")
        else:
            errors.append(
                "Kaggle: Not logged in. Run 'kagglehub.login()' or set KAGGLE_USERNAME and KAGGLE_KEY environment variables."
            )
    except Exception as e:
        errors.append(f"Kaggle: Error checking login status - {str(e)}")

    # Check Hugging Face
    try:
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get(
            "HUGGING_FACE_HUB_TOKEN"
        )
        if not hf_token:
            # Try to get from huggingface_hub cache/token file
            try:
                user_info = whoami()
                if user_info:
                    print(
                        f"✓ Hugging Face: Logged in as {user_info.get('name', 'user')}"
                    )
                else:
                    errors.append(
                        "Hugging Face: Not logged in. Run 'huggingface-cli login' or set HF_TOKEN environment variable."
                    )
            except Exception:
                errors.append(
                    "Hugging Face: Not logged in. Run 'huggingface-cli login' or set HF_TOKEN environment variable."
                )
        else:
            try:
                user_info = whoami(token=hf_token)
                if user_info:
                    print(
                        f"✓ Hugging Face: Logged in as {user_info.get('name', 'user')}"
                    )
                else:
                    errors.append(
                        "Hugging Face: Invalid token. Run 'huggingface-cli login' or set a valid HF_TOKEN environment variable."
                    )
            except Exception:
                errors.append(
                    "Hugging Face: Invalid token. Run 'huggingface-cli login' or set a valid HF_TOKEN environment variable."
                )
    except Exception as e:
        errors.append(f"Hugging Face: Error checking login status - {str(e)}")

    if errors:
        print("\n❌ Login check failed for the following services:")
        for error in errors:
            print(f"  - {error}")
        raise RuntimeError(
            "Please log in to all required services before running training."
        )

    print("\n✓ All services are logged in successfully!\n")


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
