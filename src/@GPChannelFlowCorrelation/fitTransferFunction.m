function [C_phys, G_four] = fitTransferFunction(obj, options)
    % fit(options)
    %
    % fit transfer function between measurement and reconstruction
    %
    % Optional named arguments:
    %   MaxIter      (1,1)  sets the maximum number of iterations used for
    %                       fitting correlation function using gradient descent
    %   PGTol       (1,1)   sets tolerance on convergence for gradient descent
    arguments
        obj                 (1,1)   GPChannelFlowCorrelation
        options.MaxIter     (1,1)   {mustBeInteger,mustBeNonnegative} = 100 % maximum iterations for positive definite least squares minimisation
        options.PGTol       (1,1)   double = 1e-6 % tolerance for objective gradient convergence
    end
    n_spline        = obj.n_basis(1);
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;

    %% evaluate spline basis at grid collocation points
    B0x1_grid       = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    % full spline basis
    Phi             = blkdiag(B0x1_grid, B0x1_grid, B0x1_grid);
    Phi             = full(Phi);

    %% find transfer function in x1-x1'-k2-k3 space
    R_four          = reshape(obj.Rij_four, [3*n_spline,3*n_spline,n_k2,n_k3]);
    R_four          = pagemtimes(Phi, pagemtimes(R_four, Phi'));

    %% obtain weighted cross-correlation function
    Y_four          = obj.Rij_xcorr_four / obj.n_train_hyper;
    Y_phys          = ifft(ifft(Y_four,[],5),[],6,'symmetric');
    % reshape to page matrix array format
    Y_phys          = reshape(Y_phys, [3*n_spline 3*n_spline n_k2 n_k3]);
    % find weighting function
    rho_phys        = obj.rho_train_x2(:) .* obj.rho_train_x3(:).';

    %% find transfer function
    % we have a measurement of the covariance function 
    %   C(x,x') = <u(x) v(x')>
    % and the ground truth correlation function
    %   R(x,x') = <u(x) v(x')>
    % where
    %   u(x)    = ground truth velocity field
    %   v(x)    = reconstructed velocity field
    % our objective is to find the transfer function G(x,x') which minimises
    % the residual
    %   res     = |rho * (C - R)|
    % where the Fourier coefficients of C(x,x') are given by
    %   C_k     = R_k * G_k
    % is minimised
    %
    G_four      = lsqtrans(R_four, Y_phys, rho_phys, options.MaxIter, options.PGTol);
    % reshape
    obj.Gij_four= reshape(G_four, [n_spline 3 n_spline 3 n_k2 n_k3]);

    %% find cross-correlation function
    C_four      = pagemtimes(R_four, G_four);
    C_phys      = ifft(ifft(C_four,[],4),[],3,'symmetric');
    C_phys      = fftshift(fftshift(C_phys,4),3);
    C_phys      = reshape(C_phys, [n_spline 3 n_spline 3 n_k2 n_k3]);
end
