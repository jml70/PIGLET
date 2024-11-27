function Rij = covarianceTensorDirect(obj, xp, xq, m, n, deriv, property)
    % covarianceTensor(xp, xq, m, n)
    % 
    % Evaluate the two-point covariance R(xp, xq) for
    % all pairs of data points xp and xq
    %
    % Input:
    %   xp      (3,P)   3D spatial coordinates of P points at tau(m)
    %   xq      (3,Q)   3D spatial coordinates of Q points at tau(n)
    %   m       (1,1)   time lag for first set of feature points
    %   n       (1,1)   time lag for second set of feature points
    %   deriv   (1,6)   spatial derivative to evaluate = [0 0 0 0 0 0]
    % Output:
    %   R       (3,P,3,Q) covariance between velocity vectors
    arguments
        obj     (1,1) GPChannelFlowCorrelation
        xp      (3,:) double
        xq      (3,:) double
        m       (1,1) double {mustBePositive,mustBeInteger} = 1
        n       (1,1) double {mustBePositive,mustBeInteger} = 1
        deriv   (1,6) double {mustBeNonnegative,mustBeInteger} = [0 0 0 0 0 0]
        property(1,:) = 'UU'
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
    assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
    icorrel     = obj.pairmap(m, n); % index of correlation function
    if any(deriv~=0)
        error('The evaluation of spatial derivatives is not supported by this implementation');
    end
    assert(strcmpi(property,'UU'), 'only velocity-velocity correlation is supported');

    %% evaluate spline basis functions
    B0_p    = (obj.splinebasis(xp(1,:),0));
    B0_q    = (obj.splinebasis(xq(1,:),0));

    %% preallocate memory
    Rij     = zeros(3*P, 3*Q);
    k2vec   = obj.k2vec;
    k3vec   = obj.k3vec;
    n_k2    = obj.n_k2;
    n_k3    = obj.n_k3;

    %% iterate over wavenumbers in sum
    %tic;
    conjpair= [1 obj.n_k2:-1:2];

    for ik3 = 1 : obj.n_k3
        H_k3        = reshape(obj.Rij_four(:,:,:,:,:,ik3), [3*obj.n_basis 3*obj.n_basis obj.n_k2]);
        parfor ik2 = 1 : obj.n_k2% ceil(obj.n_k2/2)
            %% evaluate phase basis functions
            phase_p = exp(-1i*(xp(2,:)*k2vec(ik2) + xp(3,:)*k3vec(ik3)));
            phase_q = exp(-1i*(xq(2,:)*k2vec(ik2) + xq(3,:)*k3vec(ik3)));

            %% evaluate fourier/spline basis functions
            Phi_p   = phase_p(:) .* B0_p;
            Phi_q   = phase_q(:) .* B0_q;
            Phi_p   = blkdiag(Phi_p, Phi_p, Phi_p);
            Phi_q   = blkdiag(Phi_q, Phi_q, Phi_q);

            %% get Fourier/spline coefficients
            %H_k     = reshape(obj.Rij_four(:,:,:,:,ik2,ik3), [3*obj.n_basis 3*obj.n_basis]);

            %% add to sum
            %[L,U]   = lu(H_k3(:,:,ik2));
            %H_k_pq  = real((Phi_p*L) * (U*Phi_q')) / (n_k2*n_k3);
            H_k_pq  = real(Phi_p * (H_k3(:,:,ik2) * Phi_q')) / (n_k2*n_k3);
            Rij     = Rij + H_k_pq;
            fprintf('k3=%d,k2=%d\n',ik3,ik2);
        end
    end

    %% reshape output
    Rij     = reshape(Rij, [P,3,Q,3]);
    Rij     = permute(Rij, [2 1 4 3]);
end