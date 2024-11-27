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
    Rij         = cell(1,1,3,Q);
    delta_ij    = eye(3);
    n_spline    = obj.n_basis(1);
    H_k         = reshape(obj.Rij_four, [3*n_spline,3*n_spline,obj.n_k2,obj.n_k3]);
    B0_q        = obj.splinebasis(xq(1,:),0);

    for q = 1 : Q
        % skip inner product with zero elements in sum
        nzelem      = find(B0_q(q,:));
        H_dot_Phi   = tensorprod(obj.Rij_four(:,:,nzelem,:,:,:), full(B0_q(q,nzelem)), 3, 2);
        % evaluate complex exponential term directly
        phase_x2    = exp(+1i*obj.k2vec(:)*xq(2,q));
        phase_x3    = exp(+1i*obj.k3vec(:)*xq(3,q));
        phase_x2    = reshape(phase_x2, [1 1 obj.n_k2 1]);
        phase_x3    = reshape(phase_x3, [1 1 1 obj.n_k3]);
        % evaluate feature vector for each velocity component
        %feature123  = H_dot_Phi .* phase_x2 .* phase_x3;
        for j = 1 : 3
            % get feature vector for this component
            feature     = squeeze(H_dot_Phi(:,:,j,:,:)) .* phase_x2 .* phase_x3;
            % interpolate field using this feature vector
            Rpi_at_q    = obj.evaluateFeatureAt(feature, xp);
            Rij{1,1,j,q}= Rpi_at_q;% 3 x Q array
        end
        %{
        for j = 1 : 3
            w_j         = delta_ij(:,j);
            % feature associated with w1 = [1;0;0], w2=[0;1;0], w3=[0;0;1]
            feature     = obj.featureVector(xq(:,q), w_j);
            disp([q j norm(feature,'fro')])
            Rpi_at_q    = obj.evaluateFeatureAt(feature, xp);
            Rij{1,1,j,q}= Rpi_at_q;% 3 x Q array
        end
        %}
    end

    %% concatenate 
    Rij         = cell2mat(Rij);
end
