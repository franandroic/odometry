# odometry
Visual odometry exercise

A 3D-2D EPnP-based visual odometry pipeline implemented in c++.

Setup for and tested on the KITTI stereo camera dataset.


Trajectory comparison of the 7th sequence calculated and ground truth:
<img width="983" height="920" alt="plot07_trajectories" src="https://github.com/user-attachments/assets/aae571b9-007a-4bd4-af64-0b2f07f7a48f" />


Build and run instructions:

Set paths for input and output data (the variable 'sequence').

Position into the build folder of the root directory and run the following commands:

	cmake ..
	
	make

Run the newly created executable and expect results in the output folder.

Required external libraries: opencv, eigen and pcl.
