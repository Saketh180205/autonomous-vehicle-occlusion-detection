import os
from roboflow import Roboflow

rf = Roboflow(api_key="VGPG6wsItER95WS4oR8m")

project = rf.workspace().project("self-driving-car")
dataset = project.version(1).download("yolov8")