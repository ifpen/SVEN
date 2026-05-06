import os

import numpy as np

import setup



cases = ["15"]#, "10", "24"] # wind velocity
cases_map = {
    'u10':dict(windVelocity = 10.05, density = 1.197, yaw = 0.0),
    'u15':dict(windVelocity = 15.06, density = 1.191, yaw = 0.0),
    'u24':dict(windVelocity = 24.05, density = 1.195, yaw = 0.0),
    'u15_yaw30':dict(windVelocity = 24.05, density = 1.195, yaw = 30.0),
}


nRotations = 10. # Number of rotations
DegreesPerTimeStep = 10. # Azimuthal step
rotationsKeptInWake = 10 # Equivalent number of rotations kept for wake length  
nearWakeLength = 360*rotationsKeptInWake # Wake length
innerIter  = 12 # Iterations for GammaBound convergence
deltaFlts = 0.01
deltaPtcles = 1e-4


# Choose if you want post process files to be written 

wakePostProcess = True
outputFrequency = 100
forcesPostProcess = True



for caseID in cases:

    windVelocity, density, yaw = cases_map[f'u{caseID}'].values()
    Blades, WindTurbine, uInfty, density = setup.define(
        windVelocity,yaw,density,nearWakeLength
        )
    
    timeStep = np.radians(DegreesPerTimeStep) / WindTurbine.rotationalVelocity
    timeEnd = np.radians(nRotations * 360.) / WindTurbine.rotationalVelocity
    times = np.arange(0., timeEnd, timeStep)


    # Post-processing directory
    outDir = f'outputs/u{caseID}'
    if yaw > 0.0: outDir += f'_yaw{yaw:d}'
    os.makedirs(outDir,exist_ok=True)

    setup.solve(
        Blades,WindTurbine,uInfty,density,deltaFlts,timeStep,times,innerIter,
        wakePostProcess,forcesPostProcess,outputFrequency,outDir
    )


