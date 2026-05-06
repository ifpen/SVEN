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

from scipy import interpolate




def define(windVelocity,yaw,density,nearWakeLength):
    sign = -1.
    hubRadius = 0.210
    nBlades = 3
    rotationalVelocity = 44.5163679
    bladePitch = sign * 0.040143
    
    dataAirfoils = np.genfromtxt(
        './geometry/mexico.blade', skip_header=1, usecols=(7), dtype='U')
    intAirfoils = np.arange(0, len(dataAirfoils))

    data = np.genfromtxt('./geometry/mexico.blade', skip_header=1)

    refRadius = data[:,2] 

    inputNodesTwistAngles = -sign * np.radians(data[:, 5])
    inputNodesChord = data[:, 6]

    f = interpolate.interp1d(data[:, 2], intAirfoils, kind='nearest')
    centersAirfoils = []
    for i in range(len(refRadius)):
        foilName = str(dataAirfoils[int(f(refRadius[i]))])
        centersAirfoils.append(Airfoil('./geometry/' + foilName, headerLength=1))

    nodesRadius = hubRadius + refRadius
    nodesTwistAngles = np.interp(refRadius, data[:, 2], inputNodesTwistAngles)
    nodesChord = np.interp(refRadius, data[:, 2], inputNodesChord)

    # Build wind turbine
    hubCenter = [0., 0., 0.]
    myWT = windTurbine(
        nBlades, hubCenter, hubRadius, rotationalVelocity, 
        windVelocity, bladePitch)
    blades = myWT.initializeTurbine(
        nodesRadius, nodesChord, nearWakeLength, centersAirfoils, 
        nodesTwistAngles, myWT.nBlades)
    
    yaw_rad = np.deg2rad(yaw)
    inflow = np.array(
        [windVelocity*np.cos(yaw_rad), windVelocity*np.sin(yaw_rad), 0.0],
        dtype=np.float32
        )

    return blades, myWT, inflow, density

# -----------------------------------------------------------------------------
# Some functions for filament outputs 
# -----------------------------------------------------------------------------

def write_filaments_tp(blades, outDir, it):

    for (iBlade, blade) in enumerate(blades):
        shape = np.shape(blade.wakeNodes)

        output = open(
            outDir + '/Filaments_Nodes_' + '_Blade_'+str(iBlade)+'_tStep_'+
            str(it)+'.tp', 'w')
        output.write('TITLE="Near-wake nodes"\n')
        output.write('VARIABLES="X" "Y" "Z" "Circulation"\n')
        output.write(
            'ZONE T="Near-wake" I='+str(shape[0])+' J='+str(shape[1]-1)+
            ', K=1, DT=(SINGLE SINGLE SINGLE SINGLE)\n')
        for j in range(np.shape(blade.wakeNodes)[1]-1):
            for i in range(np.shape(blade.wakeNodes)[0]):
                output.write(
                    str(blade.wakeNodes[i,j,0]) + " " + 
                    str(blade.wakeNodes[i,j,1]) + " " + 
                    str(blade.wakeNodes[i,j,2]) + " " +
                    str(blade.trailFilamentsCirculation[i,j]) + "\n"
                    )
        output.close()

    return



def write_blade_tp(blades, outDir, it):

    for (iBlade, blade) in enumerate(blades):
        shape = len(blade.bladeNodes)

        output = open(
            outDir + '/Blade_'+str(iBlade)+'_Nodes_tStep_'+str(it)+'.tp', 'w')
        output.write('TITLE="Near-wake nodes"\n')
        output.write('VARIABLES="X" "Y" "Z"\n')
        output.write(
            'ZONE T="Near-wake" I='+str(shape)+' J='+str(2)+
            ', K=1, DT=(SINGLE SINGLE SINGLE)\n')
        for i in range(shape):
            output.write(
                str(blade.bladeNodes[i,0]-1./4.*blade.nodeChords[i]) + " " + 
                str(blade.bladeNodes[i,1]) + " " + 
                str(blade.bladeNodes[i,2]) + "\n"
                )
        for i in range(shape):
            output.write(
                str(blade.trailingEdgeNode[i,0]) + " " + 
                str(blade.trailingEdgeNode[i,1]) + " " + 
                str(blade.trailingEdgeNode[i,2]) + "\n"
                )
        output.close()
    return


def solve(Blades,WindTurbine,uInfty,density,deltaFlts,timeStep,times,innerIter,
          wakePostProcess,forcesPostProcess,outputFrequency,outDir
          ):
    

    timeSimulation = 0.
    iterationVect = []
    startTime = time.time()

    refAzimuth = -WindTurbine.rotationalVelocity * timeStep

    # --------------------------------------------------------------------------
    # Time loop 
    # --------------------------------------------------------------------------
    for (it, t) in enumerate(times):

        refAzimuth += WindTurbine.rotationalVelocity * timeStep
        WindTurbine.updateTurbine(refAzimuth)

        print('iteration, time, finaltime: ', it, t, times[-1])
        timeSimulation += timeStep
        update(
            Blades, uInfty, timeStep, timeSimulation, innerIter, deltaFlts, 
            startTime, iterationVect
            )

        if wakePostProcess and it % outputFrequency == 0:
            write_blade_tp(Blades, outDir, it)
            write_filaments_tp(Blades, outDir, it)

        if forcesPostProcess:
            centers = Blades[0].centers

            Fn, Ft = WindTurbine.evaluateForces(density)
            with open(f'{outDir}/bladeForces_{it}.dat', 'w') as fout:
                for i in range(len(centers)):
                    fout.write(
                        str(np.linalg.norm(centers[i])) + ' ' + str(Fn[i]) + ' ' +
                        str(Ft[i]) + '\n')

    if forcesPostProcess:
        # last iteration
        liftDistribution = Blades[0].lift
        with open(f'{outDir}/liftDistribution.dat', 'w') as fout:
            for i in range(len(centers)):
                fout.write(
                    str(np.linalg.norm(centers[i])) + ' ' +
                    str(liftDistribution[i]) + ' ' +
                    str(np.degrees(Blades[0].attackAngle[i])) + ' ' +
                    str(Blades[0].effectiveVelocity[i]) + '\n'
                    )

    print('Total simulation time: ', time.time() - startTime)