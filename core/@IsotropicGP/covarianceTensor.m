function R_mnpq = covarianceTensor(obj, xp, xq, m, n, options)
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
    % Output:
    %   R       (3,P,3,Q) covariance between velocity tensors
    arguments
        obj     (1,1) IsotropicGP
        xp      (3,:) double
        xq      (3,:) double
        m       (1,1) double {mustBePositive,mustBeInteger} = 1
        n       (1,1) double {mustBePositive,mustBeInteger} = 1
        options.Derivative (1,6) double {mustBeNonnegative,mustBeInteger} = [0 0 0 0 0 0]
        options.Property    (1,:) = 'UU' % 
        options.Approximate (1,1) = true; % use approximate calculation?
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
    assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);

    %% evaluate pairwise displacement
    % unit vector of displacement
    %delta_pq    = xp(:,pp) - xq(:,qq);
    % 30/08/2024 flip sign? check later...
    delta_pq    = reshape(xq, [3 1 Q]) - xp;%xp - reshape(xq, [3 1 Q]);
    delta_pq    = delta_pq(:,:);
    r           = sqrt(sum(delta_pq.^2,1));
    rhat        = delta_pq ./ r;
    clear delta_pq;
    rhat(:,r==0)= 0; % fix divide by zero error at r=0
    rhat        = reshape(rhat, [3 P 1 Q]);
    rirj        = rhat .* permute(rhat, [3 2 1 4]);%(3,P,3,Q)
    delta_ij    = reshape(eye(3), [3 1 3 1]);

    %% evaluate correlation
    deriv       = options.Derivative;
    derivorder  = sum(deriv);
    switch derivorder
    case 0
        [RLL, RNN]  = obj.correlation(r, 0, m, n, 'Property', options.Property, 'Approximate', options.Approximate);
        RLL         = reshape(RLL, [1 P 1 Q]);
        RNN         = reshape(RNN, [1 P 1 Q]);
        R_mnpq      = rirj .* (RLL-RNN) + delta_ij .* RNN;
    case 1
        error('TODO: fix ordering');
        % get direction of unit vector r projected in gradient direction e_k
        e_k         = deriv(1:3) - deriv(4:6);% see definition of delta_pq
        rkek        = sum(e_k(:) .* rhat, 1);
        eirj        = e_k(:) .* reshape(rhat, [1 3 P Q]);
        riej        = permute(eirj, [2 1 3 4]);
        % correlation function and its derivatives
        [RLL, RNN]  = obj.correlation(r, 0, m, n);
        [dRLL,dRNN] = obj.correlation(r, 1, m, n);
        % reshape
        RLL         = reshape(RLL(:)./r(:), [1 1 P Q]);% note divide by r here
        RNN         = reshape(RNN(:)./r(:), [1 1 P Q]);
        dRLL        = reshape(dRLL, [1 1 P Q]);
        dRNN        = reshape(dRNN, [1 1 P Q]);
        rkek        = reshape(rkek, [1 1 P Q]);
        % evaluate correlation
        R_mnpq      = eye(3).*dRNN.*rkek ...
                    + (dRLL-dRNN - 2*(RLL-RNN)).*rirj.*rkek ...
                    + (RLL-RNN).*(eirj + riej);
        % correlation must vanish at r=0
        R_mnpq(:,:,r==0)=0;
        % reorder to (3,P,3,Q) covariance between data tensors
        R_mnpq      = permute(R_mnpq, [1 3 2 4]);
    otherwise
        error('spatial derivative of order %d or higher not implemented', derivorder);
    end
end