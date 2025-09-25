function w_fourier = turtle_read_checkpoint_vorticity_fourier(checkpoint_file, iter)
	% w_fourier = turtle_read_checkpoint_phys(checkpoint_file, iter)
	%
	% read physical space representation of vorticity field from TurTLE checkpoint file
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
	%	w_fourier  complex-valued array of size (N/2+1,N,N,3)
    %           corresponding to (x,y,z,component)
    %           containing the real space representation of the vorticity field
	
	%% read fourier space representation
    dataset     = sprintf('/vorticity/complex/%d', iter);
    w_fourier   = h5read(checkpoint_file, dataset);
    w_fourier   = w_fourier.r + 1i*w_fourier.i;
    N           = size(w_fourier, 4);
    % permute to xyz ordering
    % (component, x, z, y) => (x, y, z, component)
    w_fourier   = permute(w_fourier, [2 4 3 1]); 
    w_fourier   = w_fourier*N^3; % account for fftw normalisation
end