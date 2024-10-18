function J = lsqffteq(Y, C, rho, W, v)
    % J = lsqfft(Y, C, rho, W, v)
    %
    % minimise the sum of squares residual based on the Frobenius norm of
    %          N
    %   res = sum ||F_i||^2 * rho_i
    %         i=1
    % where the matrices F_i are defined by
    %   F   = ifft(G, N, 3)
    % with
    %   G_i = C_i * J_i * C_i'  - Y_i
    %
    % if posdef flag is set, then the optimisation enforces the condition
    % that J_i is positive definite
    %
    % the matrices F_i are real-valued. 
    % this imposes the condition that Y_1 and C_1 are real
    %
    % Inputs:
    %   Y_i     (n_basis,n_modes,M) objective in Fourier space
    %   C_i     (n_basis,n_modes,M) constraint matrix, representing the column space of Z_i
    %   rho     (2M-1,1)            weight for residual in physical space
    %   W_i     (n_var,n_basis,M)   weight for variance constraint
    %   v       (n_var,M)           variance constraints
    arguments
        Y       (:,:,:) 
        C       (:,:,:) 
        rho     (:,1)   
        W       (:,:,:) = []
        v       (:,1) = []
    end
    N       = size(rho,1);  % number of total Fourier modes
    assert(mod(N,2)==1, 'expected number of Fourier modes to be odd');
    M       = (N+1)/2;      % number of independent Fourier modes
    n_basis = size(C, 1);   % number of observables
    n_modes = size(C, 2);   % number of independent modes 
    
    assert(size(Y,3) == M || size(Y,3) == N, 'expected size(Y,3) to match number of Fourier modes');
    assert(size(C,3) == M || size(C,3) == N, 'expected size(C,3) to match number of Fourier modes');
    assert(size(Y,1) == n_basis && size(Y,2) == n_basis, 'expected size(Y,[1 2]) to match size(C, 1)');

    unconstrained   = isempty(W) || isempty(v);
    n_var           = size(v,1);    % size of variance constraint
    if ~unconstrained
        assert(size(W,1) == n_var, 'expected size(W,1) to match the number of variance constraints');
        assert(size(W,2) == n_modes, 'expected size(W,2) to match the number of modes');
        assert(size(W,3) == M || size(W,3) == N, 'expected size(W,3) to match the number of Fourier modes');
        % truncate W
        W = W(:,:,1:M);
    end

    %% impose conditions on Y and C
    fullsize= size(Y,3) == N; % flag to provide full sized output of Y
    % the matrices Y_i must be hermitian
    Y       = 1/2*(Y + permute(conj(Y), [2 1 3]));
    % truncate size of Y and C
    Y       = Y(:,:,1:M);
    C       = C(:,:,1:M);
    % enforce condition that C(:,:,1) is real and Y(:,:,1) is real
    Y(:,:,1) = real(Y(:,:,1));
    C(:,:,1) = real(C(:,:,1));
    
    %% pre-solve unconstrained minimisation problem
    J      = zeros(n_modes, n_modes, M);
    for m = 1 : M
        Cinv       = pinv(C(:,:,m));
        J(:,:,m)   = Cinv * Y(:,:,m) * Cinv';
    end

    % return unconstrained solution if not required
    if unconstrained
        % return fullsize solution
        if fullsize
            J = cat(3, J, conj(J(:,:,end:-1:2)));
        end
        return
    end

    %% evaluate initial guess for constrained positive definite solution
    X0  = zeros(n_modes, n_modes, M);
    for m = 1 : M
        % find nearest positive semi-definite matrix
        [Phi,lam]   = eig(J(:,:,m));
        lam         = max(0, real(diag(lam)));
        % order 
        [lam,ord]   = sort(lam, 'descend');
        Phi         = Phi(:, ord);
        Jpos        = Phi * diag(lam) * Phi';
        % ensure diagonal is real
        Jpos        = Jpos - diag(1i*imag(diag(Jpos)));
        % compute Cholesky factor J=L*L'
        [L,D]       = ldl(Jpos);
        D           = max(0, real(diag(D)));
        L           = L*diag(sqrt(D));
        X0(:,:,m)   = real(L) + imag(L).';
    end

    %% pre-calculate weights
    [res0, grad0, Lambda_pos, Lambda_neg] = fftresidual(X0(:), Y, C, rho);
    fprintf('initial residual: %10.3g\n', res0);

    %% solve minimisation problem with Lagrange multiplier constraint
    % lower bound: diagonal entries of X must be positive
    lb              = -inf(n_modes, n_modes, M);
    for m=1:n_modes
        lb(m,m,:)   = 0;
    end
    % there is no upper bound
    ub              = +inf(n_modes, n_modes, M);
    % augment with bounds 
    lb              = [-inf(n_var,1); lb(:)];
    ub              = [+inf(n_var,1); ub(:)];
    % define options
    opts            = struct();
    opts.x0         = [zeros(n_var,1); X0(:)];% initial condition
    opts.maxIts     = 10*N;% maximum number of iterations 
    % objective function
    objective       = @(X) fftresidualeq(X(:), Y, C, rho, W, v, Lambda_pos, Lambda_neg);
    % invoke solver
    [Xlam,res1,info]= lbfgsb(objective, lb(:), ub(:), opts);
    lambda          = Xlam(1:n_var);% lagrange multiplier
    X               = Xlam((n_var+1):end);% optimised variable
    fprintf('final residual:  %10.3g\n', res1);
    disp(info);

    %% evaluate solution for J
    % unflatten
    X               = reshape(X, [n_modes n_modes M]);    
    for m = 1 : M
        L           = tril(X(:,:,m), 0) + 1i*triu(X(:,:,m), 1).';
        J(:,:,m)    = L*L';
    end
    % expand J to full size output
    if fullsize
        J = cat(3, J, conj(J(:,:,end:-1:2)));
    end
    