function [c, ceq, JC, JCeq] = isotropic_nonlcon(alpha, B0_r, n_t)
    arguments
        alpha               % optimisation variable
        B0_r    (:,:) % spline basis
        n_t     (1,1) = 1
    end

    %% reshape input
    alpha           = reshape(alpha, [], 2, n_t);
    n_basis         = size(alpha,1);

    %% formulate block Toeplitz matrices
    RLL_r           = B0_r * squeeze(alpha(:,1,:));
    %RNN_r           = B0_r * squeeze(alpha(:,2,:));
    Rxx_LL          = blocktoeplitz(RLL_r);
    %Rxx_NN          = blocktoeplitz(RNN_r);

    %% find eigenvalues
    [Phi_LL, lam_LL]= eig(Rxx_LL);
    %[Phi_NN, lam_NN]= eig(Rxx_NN);
    lam_LL          = real(diag(lam_LL));
    %lam_NN          = real(diag(lam_NN));
    c               = -[lam_LL];%; lam_NN]; % c(x)<=0
    ceq             = [];

    %% optionally return jacobian

end