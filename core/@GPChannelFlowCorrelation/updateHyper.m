function Rij_grid = updateHyper(obj, options)
    % update Kernel hyperparameters based on the training data accumulated
    % by addTrainingData
    arguments
        obj                 (1,1)   GPChannelFlowCorrelation
        options.Solenoidal  (1,1)   logical = true % flag to apply solenoidal constraint
        options.Symmetry    (1,1)   logical = true % flag to apply mirror symmetry constraint
        options.NoSlip      (1,1)   logical = true % flag to apply wall boundary constraint
        options.IsotropicNoise (1,1) logical = true % flag to use isotropic noise
    end
    n_spline        = obj.n_basis(1);
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;

    %% estimate noise variance
    % anisotropic noise model
    u_noise_var     = obj.CtC_noise \ obj.CtY_noise;
    if options.IsotropicNoise
        % approximate with isotropic noise model
        obj.noiseVariance= mean(u_noise_var);
        fprintf('noise: %g\n', obj.noiseVariance);
    else
        obj.noiseVariance = u_noise_var(:);
        fprintf('noise: %g %g %g\n', obj.noiseVariance);
    end
    
    %% new Kernel hyperparameters
    Rij_four        = obj.Rij_train_four / obj.n_train_hyper;
    Rij_four        = reshape(Rij_four, [3*n_spline 3*n_spline n_k2 n_k3]);

    %% formulate continuity constraint
    fprintf('applying linear constraints...\n');
    Q_proj          = obj.constrainedKernel(options.Solenoidal, options.NoSlip);

    % project
    Rij_four        = pagemtimes(Q_proj, 'ctranspose', pagemtimes(Rij_four, Q_proj), 'none');
    Rij_four        = pagemtimes(Q_proj, pagemtimes(Rij_four, 'none', Q_proj, 'ctranspose'));

    %% ensure mirror symmetry in plane x3=0
    % under the mirror symmetry transformation in x3=0
    %   x1 -> x1, x2 -> x2, x3 -> -x3
    %   x1 -> x1, k2 -> k2, k3 -> -k3
    %    u -> u ,  v -> v ,  w -> -w
    % hence:
    %   Rij(x1', x1, kx2, kx3) = Rij(x1', x1, kx2, -kx3)
    %       for (i,j) = (1,1), (2,2), (3,3), (1,2), (2,1)
    % and
    %   Rij(x1', x1, kx2, kx3) =-Rij(x1', x1, kx2, -kx3)
    %       for (i,j) = (1,3), (3,1), (2,3), (3,2)
    if options.Symmetry
        fprintf('enforcing mirror symmetry...\n');
        ik3p            = 1 : n_k3;
        ik3m            = knnsearch(obj.k3vec(:), -obj.k3vec(:), 'K', 1);
        Rij_four        = reshape(Rij_four, [n_spline 3 n_spline 3 obj.n_k2 obj.n_k3]);
        for i = 1 : 3
            for j = 1 : 3
                flipsign= (1 - 2*(i==3)) * (1 - 2*(j==3));
                Rij_four(:,i,:,j,:,ik3p)  = 1/2*(Rij_four(:,i,:,j,:,ik3p) + flipsign * Rij_four(:,i,:,j,:,ik3m));
            end
        end
        Rij_four        = reshape(Rij_four, [n_spline*3 n_spline*3 obj.n_k2 obj.n_k3]);
    end

    %% ensure symmetry
    Rij_four    =  1/2*(Rij_four + pagectranspose(Rij_four));

    %% sanity check: eigenvalues
    % numerical errors mean that eigenvalues of Rij can become negative
    % here we ensure that eigenvalues stay positive
    sigma_min   = zeros(n_k2,n_k3);
    for ik2 = 1 : n_k2
        for ik3 = 1 : n_k3
            % project onto nearest positive definite matrix
            [Q,sigma]   = eig(Rij_four(:,:,ik2,ik3));
            sigma       = diag(real(sigma));
            Hk          = Q * diag(max(0,sigma)) * Q';
            Hk          = 1/2*(Hk+Hk');
            Rij_four(:,:,ik2,ik3) = Hk;
            % store eigenvalues
            sigma_min(ik2,ik3) = min(sigma);
        end
    end
    fprintf('min eig: %g\n', min(sigma_min(:)));

    %% finalise solution
    % reshape to [n_spline 3 n_spline 3 n_k2 n_k3]
    Rij_four        = reshape(Rij_four, [n_spline 3 n_spline 3 obj.n_k2 obj.n_k3]);
    % update model 
    obj.Rij_four    = Rij_four;
    obj.modelEpoch  = obj.trainingEpoch + 1; % increment epoch
    obj.Rij_four_sqrt=[];% delete this; it will be recomputed later if needed

    %% evaluate solution on Cartesian grid
    % evaluate spline basis at grid collocation points
    B0x1_grid       = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    % inverse transform
    Rij_grid        = ifft(ifft(obj.Rij_four,[],5),[],6,'symmetric');
    % shift origin to r2vec==0, r3vec==0
    Rij_grid        = fftshift(fftshift(Rij_grid,6),5);
    % evaluate inner product with spline
    Rij_grid        = tensorprod(full(B0x1_grid), Rij_grid, 2, 1);% size now n_spline,3,n_spline,3,n_k2,n_k3
    Rij_grid        = tensorprod(Rij_grid, full(B0x1_grid), 3, 2);% size now n_spline,3,3,n_k2,n_k3,n_spline
    % order as n_spline,n_spline,n_k2,n_k3,3,3
    Rij_grid        = permute(Rij_grid, [1 6 4 5 2 3]);
end
    
