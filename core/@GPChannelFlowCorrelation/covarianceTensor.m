function Rij = covarianceTensor(obj, xp, xq, m, n, options)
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
        options.Derivative  (1,6) double {mustBeNonnegative,mustBeInteger} = [0 0 0 0 0 0]
        options.Property    (1,:) = 'UU'
        options.Exact       (1,1) logical = false % evalate exact
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
    assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
    icorrel     = obj.pairmap(m, n); % index of correlation function
    deriv       = options.Derivative;
    if any(deriv~=0)
        error('The evaluation of spatial derivatives is not supported by this implementation');
    end
    property    = options.Property;
    assert(strcmpi(property,'UU'), 'only velocity-velocity correlation is supported');

    %% approximate method: use splines
    if ~options.Exact
        Rij     = obj.covarianceTensorApproximate(xp,xq,m,n);
        return;
    end

    %% exact method: evaluate feature vector for each position q
    delta_ij    = eye(3);
    n_spline    = obj.n_basis(1);
    H_k         = reshape(obj.Rij_four, [3*n_spline,3*n_spline,obj.n_k2,obj.n_k3]);
    B0_q        = obj.splinebasis(xq(1,:),0);
    maxchunk    = feature('numcores')*16;
    n_chunks    = ceil(Q/maxchunk);
    Rij         = cell(1,1,1,n_chunks);

    for q0 = 1 : maxchunk : Q
        q           = q0 : min(q0+maxchunk-1, Q);
        chunk       = ceil(q0/maxchunk);
        chunklen    = length(q);
        % skip inner product with zero elements in sum
        H_dot_Phi   = tensorprod(obj.Rij_four, full(B0_q(q,:)), 3, 2);
        H_dot_Phi   = permute(H_dot_Phi, [1 2 4 5 3 6]);%(n_spline,3,n_k2,n_k3,3,chunklen)
        % evaluate complex exponential term directly
        phase_x2    = exp(+1i*obj.k2vec(:)*xq(2,q));
        phase_x3    = exp(+1i*obj.k3vec(:)*xq(3,q));
        phase_x2    = reshape(phase_x2, [1 1 obj.n_k2 1 1 chunklen]);
        phase_x3    = reshape(phase_x3, [1 1 1 obj.n_k3 1 chunklen]);
        % evaluate feature vector for each velocity component
        feature123  = H_dot_Phi .* phase_x2 .* phase_x3;
        feature123  = reshape(feature123, n_spline, 3, obj.n_k2, obj.n_k3, []);
        Rpi_at_q    = obj.evaluateWeightsAt(feature123, xp);
        Rpi_at_q    = reshape(Rpi_at_q, 3, P, 3, chunklen);
        Rij{1,1,1,chunk} = Rpi_at_q;
        disp(q);
    end
    Rij = cell2mat(Rij);
%{
    %% exact method: evaluate inner product with delta function
    delta    = zeros(3,Q,3,Q);
    for q = 1 : Q
        delta(1,q,1,q) = 1;
        delta(2,q,2,q) = 1;
        delta(3,q,3,q) = 1;
    end
    delta       = reshape(delta, [3 Q 3*Q]);
    Rij         = obj.covarianceInnerProduct({xp}, {xq}, {delta}, 1, 1);
    Rij         = reshape(Rij, 3, P, 3, Q);
end
%}