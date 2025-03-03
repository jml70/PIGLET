function G_four = lsqtrans(R_four, Y_phys, rho_phys, maxiter, pgtol)
    % for the autocorrelation function $R(x,x')$ defined by fourier
    % coefficients $R_k$, and cross-correlation function $C(x,x')$ defined
    % by fourier coefficients $C_k$, find the transfer function G_k 
    % such that the transformed correlation function
    %   RG = R_k * G_k
    %
    % minimises the sum of squares error
    %   |rho * (C - RG)|
    % where 
    %   C = ifft(ifft(Cij_four,[],4),[],3)
    %   RG= ifft(ifft(Rij_four,[],4),[],3)
    arguments
        R_four      (:,:,:,:)
        Y_phys      (:,:,:,:)
        rho_phys    (:,:)
        maxiter     (1,1) {mustBeInteger} = 100 % maximum number of iterations
        pgtol       (1,1) = 1e-5                % tolerance on gradient for convergence
    end

    %% sanity checks on input
    M               = size(R_four,1);
    assert(size(R_four,2) == M, 'first two dimensions of R_k must be the same');
    P               = size(R_four,3);
    Q               = size(R_four,4);
    assert(isequal(size(R_four), size(Y_phys)), 'R_k and Y_x must be same dimension');
    assert(size(rho_phys,1)==P && size(rho_phys,2)==Q, 'rho_phys should be size(R_phys,[3 4])')
    rho_phys        = shiftdim(rho_phys,-2); % reshape to 1,1,P,Q

    n_param         = M*M*P*Q;

    %% initial guess
    G0              = repmat(eye(M), 1, 1, P, Q);
    % identify complex conjugate pairs
    p_prime         = [1 P:-1:2];   % complex conjugate pair of p=1:P
    q_prime         = [1 Q:-1:2];   % complex conjugate pair of q=1:Q
    % flatten and encode initial guess
    Gflat           =   (G0 + G0(:,:,p_prime,q_prime))/2 ...
                    -1i*(G0 - G0(:,:,p_prime,q_prime))/2;
    Gflat           = real(Gflat(:));

    %% solve minimisation problem
    % define options
    opts            = struct();
    opts.x0         = Gflat;    % initial condition
    opts.maxIts     = maxiter;  % maximum number of iterations 
    opts.maxTotalIts= maxiter;  % max total number of iterations including linesearch
    opts.pgtol      = pgtol;    % tolerance for convergence
    opts.factr      = 1e1;      % see lbfgsb source code. "1e1 for high accuracy"
    opts.m          = 5;       % Number of limited-memory vectors to use in the algorithm
    % there are no bounds
    lb              = -inf(n_param,1);
    ub              = +inf(n_param,1);
    % objective function
    objective       = @(G) lsqtrans_residual(G, R_four, Y_phys, rho_phys);
    % invoke solver
    [Gflat,res1,info]= lbfgsb(objective, lb(:), ub(:), opts);
    fprintf('final residual:  %10.3g\n', res1);
    disp(info);

    %% decode parametrisation of model G
    % reshape to page array format
    G_four          = reshape(Gflat, [M M P Q]);
    % enforce conjugate symmetry of transfer function matrix G
    G_four          =   (G_four + G_four(:, :, p_prime, q_prime))/2 ...
                    +1i*(G_four - G_four(:, :, p_prime, q_prime))/2;
end

