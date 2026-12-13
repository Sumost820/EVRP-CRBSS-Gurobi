"""批测"""

from pathlib import Path

import pytest
from gurobiModel import runModel


# 路径和参数
projectDir = Path(__file__).resolve().parent
dataDir = projectDir / "data" / "test"
instancePaths = sorted(dataDir.rglob("*.txt"))
resultDir = projectDir / "results"
copyCount = 5                # 每个物理电站的复制数，表示可以被访问的次数（如果充电，每次访问后选择1个充电桩）
chargerCount = 1             # 每站充电桩数量
swapDeviceCount = 1          # 每站换电设备数量
# 也可分别按物理站配置，字典须覆盖本次算例的所有电站。例如：
# chargerCount = {"S1": 2, "S2": 0, "S3": 3, "S4": 1, "S5": 1}
# swapDeviceCount = {"S1": 0, "S2": 1, "S3": 2, "S4": 0, "S5": 1}
chargeVehicleCount = 10      # C-type 车辆数（上限），None 表示不限制
swapVehicleCount = 10        # S-type 车辆数（上限），None 表示不限制
timeLimit = 3600


@pytest.mark.parametrize("instancePath", instancePaths, ids=[path.stem for path in instancePaths])
def testGurobiModel(instancePath):
    result = runModel(
        instancePath,
        copyCount=copyCount,
        chargerCount=chargerCount,
        swapDeviceCount=swapDeviceCount,
        chargeVehicleCount=chargeVehicleCount,
        swapVehicleCount=swapVehicleCount,
        timeLimit=timeLimit,
        outputDir=resultDir,
    )

    assert result["status"] in ["OPTIMAL", "TIME_LIMIT"], f"{result['status']}，诊断：{result['iisConstraints']}"
    assert result["hasSolution"], "时限内未找到可行解"
    assert not result["issues"], result["issues"]
