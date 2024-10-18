function w_phys = turtle_read_checkpoint_vorticity_phys(checkpoint_file, iter)
	% w_phys = turtle_read_checkpoint_phys(checkpoint_file, iter)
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
	%	w_phys  real-valued array of size (N,N,N,3)
    %           corresponding to (x,y,z,component)
    %           containing the real space representation of the vorticity field
	
	%% read fourier space representation
    w_fourier   = turtle_read_checkpoint_vorticity_fourier(checkpoint_file, iter);
    N           = size(w_fourier,2);

	%% inverse fourier transform
    w_phys      = ifft(w_fourier, N, 3);
    w_phys      = ifft(w_phys   , N, 2);
    w_phys      = ifft(w_phys   , N, 1, 'symmetric');
    % check:
    %     x=randn(1,1024);
    %     X=fft(x,1024,2);
    %     xp=ifft(X(1:513),1024,2,'symmetric');
    %     disp(norm(xp-x));
end