function R_pq = covarianceTensor(obj, xp, xq, options)
    % covarianceTensor(xp, xq, m, n)
    % 
    % Evaluate the two-point covariance R(xp, xq) for
    % all pairs of data points xp and xq
    %
    % Input:
    %   xp      (3,P)   3D spatial coordinates of P points
    %   xq      (3,Q)   3D spatial coordinates of Q points
    % Optional input arguments:
    %   Approximate (1,1) if true, use approximate calculation for
    %               correlation functions. output is not guaranteed to be definite.
    %   Matrix      (1,1) if true, return output in matrix format
    % Output:
    %   R       (3,P,3,Q) covariance between velocity at points xp,xq
    % if Matrix == true,
    %   R       (3P,3Q)   covariance in matrix form
    arguments
        obj     (1,1) IsotropicGP
        xp      (3,:) double
        xq      (3,:) double
        options.Approximate (1,1) logical = false; % if true, use approximate calculation
        options.Matrix (1,1) logical = false; % if true, return 
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);

    %% evaluate pairwise displacement
    % unit vector of displacement
    %delta_pq    = xp(:,pp) - xq(:,qq);
    % 30/08/2024 flip sign? check later...
    delta_pq    = reshape(xq, [3 1 Q]) - xp;% size (3,P,Q)
    delta_pq    = delta_pq(:,:); % (3,P*Q)
    r           = sqrt(sum(delta_pq.^2,1));
    rhat        = delta_pq ./ r;
    clear delta_pq;
    rhat(:,r==0)= 0; % fix divide by zero error at r=0
    rhat        = reshape(rhat, [3 P 1 Q]);
    rirj        = rhat .* permute(rhat, [3 2 1 4]);%(3,P,3,Q)
    % fix origin
    delta_ij    = reshape(eye(3), [3 1 3 1]);

    %% evaluate correlation
    [RLL, RNN]  = obj.correlation(r, 'Approximate', options.Approximate);
    RLL         = reshape(RLL, [1 P 1 Q]);
    RNN         = reshape(RNN, [1 P 1 Q]);
    % Equation (6.44) from Pope (2000)
    R_pq        = rirj .* (RLL-RNN) + delta_ij .* RNN;

    %% return optionally in matrix form
    if options.Matrix
        R_pq = reshape(R_pq, [3*P, 3*Q]);
    end
end