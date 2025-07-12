function updateKernelStandardDeviation(obj, options)
    arguments
        obj                 (1,1)   GPChannelFlowCorrelation
        options.ForceUpdate (1,1)   logical = true
    end
    % update the temporary property obj.Rij_four_sqrt, which contains the
    % matrix square root of obj.Rij_four

    %% check if update required
    update              = isempty(obj.Rij_four_sqrt) || options.ForceUpdate;
    if ~update
        return;       
    end

    %% ensure conjugate symmetry of model
    n_spline            = obj.n_basis;
    n_k2                = obj.n_k2;
    n_k3                = obj.n_k3;

    % index of conjugate symmetry pairs
    iconj2              = [1 n_k2:-1:2];
    iconj3              = [1 n_k3:-1:2];

    % ensure conjugate symmetry 
    obj.Rij_four        = 1/2*(obj.Rij_four + conj(obj.Rij_four(:,:,:,:,iconj2,iconj3)));

    %% update standard deviation
    % preallocate memory
    Hk_sqrt             = zeros(3*n_spline, 3*n_spline, n_k2, n_k3);

    for ik2 = 1 : obj.n_k2
        for ik3 = 1 : obj.n_k3
            H0          = reshape(obj.Rij_four(:,:,:,:,ik2,ik3), 3*n_spline, 3*n_spline);
            % compensate for normalisation, and ensure Hermitian
            H0          = 1/2*(H0+H0') * n_k2 * n_k3;
            % find matrix sqrt whilst ensuring positive definite solution
            [Q,D]       = eig(H0);
            rootD       = sqrt(max(0, diag(D)));% ensure positive and real
            Hk_sqrt(:,:,ik2,ik3) = Q*diag(rootD)*Q';
        end
    end
    % save into object
    obj.Rij_four_sqrt   = Hk_sqrt;
end