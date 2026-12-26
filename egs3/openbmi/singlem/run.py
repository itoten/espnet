"""Run the stages of the OpenBMI SingLEM pretraining recipe."""

from espnet3.systems.launch import launch
from espnet3.systems.singlem.system import SingLEMSystem

if __name__ == "__main__":
    launch(SingLEMSystem)
