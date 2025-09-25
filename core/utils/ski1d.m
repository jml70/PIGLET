function K = ski1d(x, R, xp, xq)
    % ski1d(x, R, xp, xq)
    % Structured Kernel Interpolation in 1D using linear interpolation
    %
    % Input:
    %   x       (1,N)   grid points
    %   R       (1,N)   autocorrelation sequence at grid points
    %   xp      (1,P)   coordinates of P points
    %   xq      (1,Q)   coordinates of Q points
    % Output:
    %   K       (P,Q)   covariance between points xp and xq
    arguments
        x       (1,:)   double
        R       (1,:)   double
        xp      (1,:)   double
        xq      (1,:)   double
    end

    %% check size of inputs
    N      = size(x,2);
    P      = size(xp,2);
    Q      = size(xq,2);
    assert(size(R,2)==N, 'R should be size (1,%d)', N);

    %% shift coordinate system to [0,domain]
    dx     = mean(diff(x));
    domain = dx * N;
    x      = x - x(1);
    xp     = mod(xp - x(1), domain);
    xq     = mod(xq - x(1), domain);
    
    %% compute interpolating function
    % use linear interpolant to interpolate the sequence
    % u = [u(x(1)), u(x(2)), ..., u(x(N))]
    % assuming periodicity in x
    xpad   = [x, domain];
    PhiP   = interp1(xpad, [eye(N); 1, zeros(1,N-1)], xp, 'linear');
    PhiQ   = interp1(xpad, [eye(N); 1, zeros(1,N-1)], xq, 'linear');
    % PhiP is size (P,N)
    % PhiQ is size (Q,N)
    

    % convert to sparse
    PhiP    = sparse(PhiP);
    PhiQ    = sparse(PhiQ);
    K       = zeros(P,Q);
    for q = 1 :Q
        S      = skimat(PhiP, PhiQ(q,:));
        K(:,q) = S * R(:);
    end

    % check: compare to direct evaluation
    %Rcirc  = toeplitz(R, [R(1) fliplr(R(2:end))]);
    %K      = PhiP * Rcirc * PhiQ.';
end