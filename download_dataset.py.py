from roboflow import Roboflow

rf = Roboflow(api_key="rf_S2KQLgU87bd1ckeZJM4Txl5RnEn1")

project = rf.workspace("roboflow-100").project("bdd100k-traffic-signs")

dataset = project.version(1).download("yolov8")