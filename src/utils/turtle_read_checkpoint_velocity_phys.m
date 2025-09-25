function u_phys = turtle_read_checkpoint_velocity_phys(checkpoint_file, iter)
	% u_phys = turtle_read_checkpoint_phys(checkpoint_file, iter)
	%
	% read physical space representation of velocity field from TurTLE checkpoint file
	%
	% TurTLE checkpoint file format is HDF5 file with complex-valued fields
    % /vorticity/complex/<iter>
    % these are consistent with numpy memoryview of
	% Fourier space representations of 3D vector fields consist of contiguous arrays,
	% with the shape (ny, nz, nx/2+1, 3): ky is the slowest coordinate, kx the fastest;
	% each triplet of 3 complex numbers is then the (x,y,z) components
	%
	% Input:
	%	fname	file name to checkpoint file
    %   iter    iteration to load from checkpoint
	%
	% Output:
	%	u_phys  real-valued array of size (N,N,N,3)
    %           corresponding to (x,y,z,component)
    %           containing the real space representation of the vorticity field
	
	%% read fourier space representation of velocity field
    u_phys      = turtle_read_checkpoint_velocity_fourier(checkpoint_file, iter);
    N           = size(u_phys,2);

	%% inverse fourier transform
    u_phys      = ifft(u_phys, N, 3);
    u_phys      = ifft(u_phys, N, 2);
    u_phys      = ifft(u_phys, N, 1, 'symmetric');
end