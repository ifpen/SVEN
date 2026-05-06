import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)
parent_of_project_dir = os.path.dirname(project_dir)
sys.path.append(parent_of_project_dir)

from sven.windTurbine import *
from sven.airfoil import *
from sven.blade import *
from sven.solver import *


import setup


# Post-processing directory
outDir = 'outputs'
if not os.path.exists(outDir):
    os.makedirs(outDir)
else:
    print("Directory ", outDir, " already exists")
    
cases = ["15"]#, "10", "24"] # wind velocity
cases_map = {
    '10':dict(windVelocity = 10.05, density = 1.197),
    '15':dict(windVelocity = 15.06, density = 1.191),
    '24':dict(windVelocity = 24.05, density = 1.195),
}


nRotations = 10. # Number of rotations
DegreesPerTimeStep = 10. # Azimuthal step
rotationsKeptInWake = 10 # Equivalent number of rotations kept for wake length  
nearWakeLength = 360*rotationsKeptInWake # Wake length
innerIter  = 12 # Iterations for GammaBound convergence


# Choose if you want post process files to be written 

wakePostProcess = True
outputFrequency = 100
forcesPostProcess = True


for caseID in cases:
    windVelocity, density = cases_map[caseID].values()
    Blades, WindTurbine, uInfty, density, deltaFlts, deltaPtcles = (
        setup.NewMexicoWindTurbine(windVelocity,density,nearWakeLength)
        )
    
    timeStep = np.radians(DegreesPerTimeStep) / WindTurbine.rotationalVelocity
    
    timeEnd = np.radians(nRotations * 360.) / WindTurbine.rotationalVelocity
    refAzimuth = -WindTurbine.rotationalVelocity * timeStep
    timeSteps = np.arange(0., timeEnd, timeStep)

# -----------------------------------------------------------------------------
# Time loop 
# -----------------------------------------------------------------------------

    timeSimulation = 0.
    iterationVect = []
    startTime = time.time()

    for (it, t) in enumerate(timeSteps):

        refAzimuth += WindTurbine.rotationalVelocity * timeStep
        WindTurbine.updateTurbine(refAzimuth)

        print('iteration, time, finaltime: ', it, t, timeSteps[-1])
        partsPerFil = 1
        timeSimulation += timeStep
        update(
            Blades, uInfty, timeStep, timeSimulation, innerIter, deltaFlts, 
            startTime, iterationVect)

        

        if wakePostProcess and it % outputFrequency == 0:
            setup.write_blade_tp(Blades, outDir, it)
            setup.write_filaments_tp(Blades, outDir, it)

        if(forcesPostProcess):
            centers = Blades[0].centers

            Fn, Ft = WindTurbine.evaluateForces(density)
            output = open(
                'outputs/bladeForces_case_'+caseID+'_'+str(it)+'.dat', 'w')
            for i in range(len(centers)):
                output.write(
                    str(np.linalg.norm(centers[i])) + ' ' + str(Fn[i]) + ' ' +
                    str(Ft[i]) + '\n')
            output.close()

            output = open('outputs/liftDistribution_case_'+caseID+'.dat', 'w')
            liftDistribution = Blades[0].lift
            for i in range(len(centers)):
                TwistAndPitch = WindTurbine.bladePitch + .5 * (
                    WindTurbine.nodesTwistAngles[i] + 
                    WindTurbine.nodesTwistAngles[i + 1])
                aoa_th = np.degrees(
                    np.arctan2(
                        uInfty, 
                        WindTurbine.rotationalVelocity * centers[i][1]
                        ) - TwistAndPitch)
                output.write(
                    str(np.linalg.norm(centers[i])) + ' ' +
                    str(liftDistribution[i]) + ' ' +
                    str(np.degrees(Blades[0].attackAngle[i])) + ' ' +
                    str(Blades[0].effectiveVelocity[i]) + '\n')
            output.close()

    print('Total simulation time: ', time.time() - startTime)


