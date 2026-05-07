function fit(obj, options)
    % fit model hyperparameters to training data
    % using expectation-maximisation routine
    %
    % Input parameters:
    %   options.UpdateMean      (1,1)  logical whether to update mean flow in M-step
    %   options.IsotropicNoise  (1,1)  logical whether to use isotropic noise model
    arguments
        obj                     (1,1)      HomogeneousGP
        options.UpdateMean      (1,1)      logical = true % whether to update mean flow in M-step
        options.IsotropicNoise  (1,1)      logical = true % whether to use isotropic noise model
        options.MirrorSymmetry  (3,1)      logical = [false; false; false] % whether to enforce mirror symmetry in each dimension
    end

    %% update mean flow
    if options.UpdateMean
        obj.meanWeights = obj.meanWeightSum / obj.nWeightSum;
    end

    %% update noise model
    noiseVariance = obj.CtC_noise \ obj.CtY_noise;
    if options.IsotropicNoise
        obj.noiseVariance = mean(noiseVariance);
    else
        obj.noiseVariance = noiseVariance;
    end

    %% update kernel hyperparameters
    kernel  = obj.varWeightSum / obj.nWeightVarSum;
    % enforce mirror symmetry in each direction
    if options.MirrorSymmetry(1)
        % under the transformation x-> -x, u -> -u, v->v, w->w
        % the kernel should be invariant
        ik1p    = [1 obj.n_x(1):-1:2];
        P       = diag([-1; 1; 1]);
        kernel  = 0.5 * (kernel + pagemtimes(P, pagemtimes(kernel(:,:,ik1p,:,:), P)) );
    end
    if options.MirrorSymmetry(2)
        % under the transformation y-> -y, u -> u, v-> -v, w->w
        % the kernel should be invariant
        ik2p    = [1 obj.n_x(2):-1:2];
        P       = diag([1; -1; 1]);
        kernel  = 0.5 * (kernel + pagemtimes(P, pagemtimes(kernel(:,:,:,ik2p,:), P)) );
    end
    if options.MirrorSymmetry(3)
        % under the transformation z-> -z, u -> u, v-> v, w->-w
        % the kernel should be invariant
        ik3p    = [1 obj.n_x(3):-1:2];
        P       = diag([1; 1; -1]);
        kernel  = 0.5 * (kernel + pagemtimes(P, pagemtimes(kernel(:,:,:,:,ik3p), P)) );
    end
    % ensure conjugate symmetry
    ik1p    = [1 obj.n_x(1):-1:2];
    ik2p    = [1 obj.n_x(2):-1:2];
    ik3p    = [1 obj.n_x(3):-1:2];
    kernel  = 0.5 * (kernel + kernel(:,:,ik1p,ik2p,ik3p));
    % ensure exact Hermitian symmetry
    kernel  = 0.5 * (kernel + pagectranspose(kernel));
    % factorise 
    [Q,D]   = pageeig(kernel, 'matrix');
    assert(all(D(1,1,:) <= D(2,2,:)) && all(D(2,2,:) <= D(3,3,:)), 'eigenvalues should be in ascending order');
    D       = max(D, 0); % ensure eigenvalues are all non-negative
    obj.kernelFactor = pagemtimes(Q(:,2:3,:,:,:), sqrt(D(2:3,2:3,:,:,:)));
    % check: kernel should be close to its factorisation
    kernel_check = pagemtimes(obj.kernelFactor, 'none', obj.kernelFactor, 'ctranspose');
    fprintf('kernel factorisation error:\n');
    fprintf('   L_2   = %g\n', norm(kernel-kernel_check,'fro'));
    fprintf('   L_inf = %g\n', max(abs(kernel(:)-kernel_check(:))));
    % account for Fourier normalisation
    obj.kernelFactor = obj.kernelFactor / sqrt(prod(obj.n_x));
    % update variance based on new kernel
    R00 = obj.updateVariance();
    fprintf('variance after fitting: %g %g %g\n', R00);

    %% increment model epoch
    obj.modelEpoch     = obj.trainingEpoch + 1; % increment epoch
end