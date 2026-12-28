"""Run the stages of this SingLEM pretraining recipe."""

from espnet3.systems.launch import launch
from espnet3.systems.singlem.system import SingLEMSystem

if __name__ == "__main__":
    launch(SingLEMSystem)
