function [J, Yhat] = lsqrdft2(Y, C, rho, options)
    % J = lsqrdft2(Y, C, rho)
    %
    % minimise the sum of squares residual based on the Frobenius norm of
    %          P   Q
    %   res = sum sum ||F_ij||^2 * rho_ij
    %         i=1 j=1
    % where the matrices F_ij are defined by
    %   F   = ifft(ifft(G, P, 3), Q, 4, 'symmetric') 
    % with
    %   G(:,:,i,j) = C(:,:,i,j)*J_ij*C(:,:,i,j)' - Y(:,:,i,j)
    %
    % for the optimisation variable J_{ij}, which is a set of Hermitian
    % matrices
    %
    % if options.n_max_iter flag is set, then the optimisation enforces the condition
    % that J_ij is positive definite
    %
    % the matrices F_i are real-valued. 
    %
    % Inputs:
    %   Y       (n_basis,n_modes,P,Q)   objective in Fourier space
    %   C       (n_basis,n_modes,P,Q)   constraint matrix, representing the column space of Z_i
    %   rho     (P,Q)                   weight for residual in physical space
    %   options.n_max_iter  logical     maximum iterations for L-BFGS
    %   pgtol   (1,1)                   tolerance on objective gradient for convergence, default = 1e-5
    arguments
        Y       (:,:,:,:) 
        C       (:,:,:,:) 
        rho     (:,:,:,:)   
        options.n_max_iter (1,1) {mustBeInteger} = 10 % maximum number of iterations
        options.pgtol   (1,1) = 1e-5 % tolerance on gradient for convergence
        options.Y0   = []; % initial guess
    end
    P       = size(rho,3);  % number of total Fourier modes
    Q       = size(rho,4);  % 
    Qhalf   = (Q+1)/2;      % truncated size for real modes
    assert(mod(P,2)==1, 'expected number of Fourier modes to be odd');
    assert(mod(Q,2)==1, 'expected number of Fourier modes to be odd');

    n_basis = size(C, 1);   % number of observables
    n_modes = size(C, 2);   % number of independent modes 
    n_indep = (P*Q+1)/2;
    assert(size(Y,1) == n_basis && size(Y,2) == n_basis, 'expected size(Y,[1 2]) to match size(C, 1)');
    assert(size(Y,3) == P, 'expected size(Y,3) to match size(rho,3)');
    assert(size(C,3) == P, 'expected size(C,3) to match size(rho,3)');
    assert(size(C,4) == Q, 'expected size(Y,4) to match size(rho,4)');
    assert(size(Y,4) == Q, 'expected size(Y,4) to match size(rho,4)');

    %% impose conditions on Y and C
    % the matrices Y_ij must be Hermitian
    Y       = 1/2*(Y + pagectranspose(Y));
    if ~isempty(options.Y0)
        Y0  = 1/2*(options.Y0 + pagectranspose(options.Y0));
    else
        Y0  = Y;
    end

    %% pre-solve unconstrained minimisation problem
    J0      = zeros(n_modes, n_modes, P, Q);
    for pq = 1 : P*Q
        Cinv       = pinv(C(:,:,pq));
        J0(:,:,pq)  = Cinv * Y0(:,:,pq) * Cinv';
    end
    J0      = 1/2*(J0 + pagectranspose(J0));% ensure Hermitian

    % return unconstrained solution if not required
    if options.n_max_iter < 1
        if nargout > 1
            Yhat=pagemtimes(C, pagemtimes(J0, 'none', C, 'ctranspose'));
        end
        return
    end

    %% reduce model to list of independent mode pairs
    [~,pqpairs] = idftmtx2(ones(P,Q));
    assert(size(pqpairs,1) == n_indep, 'expected %d independent Fourier modes', n_indep);

    %% evaluate initial guess for constrained positive definite solution
    X0  = zeros(n_modes, n_modes, n_indep);
    for m = 1 : n_indep
        % find nearest positive semi-definite matrix
        pq          = pqpairs(m,1);
        [Phi,lam]   = eig(J0(:,:,pq));
        lam         = max(0, real(diag(lam)));
        maxeig      = max(lam);
        %fprintf('mode=%d, %0.2f%% excess energy\n', pq, 100*(sum(lam) / trace(J0(:,:,pq)) - 1) );
        % order 
        [lam,ord]   = sort(lam, 'descend');
        Phi         = Phi(:, ord);
        Jpos        = Phi * diag(lam) * Phi';
        % ensure J is Hermitian
        Jpos        = 1/2*(Jpos+Jpos');
        % compute Cholesky factor J=L*L'
        % if cholesky fails, add a small nugget on diagonal and try again
        [L,p]       = chol(Jpos,'lower');
        while p ~= 0
            Jpos    = Jpos + eye(size(Jpos))*maxeig*1e-10;% gives condition number of ~10^10
            [L,p]   = chol(Jpos,'lower');
        end
        X0(:,:,m)   = real(L) + imag(L).';
    end
    clear J0;
    %% solve minimisation problem with Lagrange multiplier constraint
    % lower bound: diagonal entries of X must be positive
    lb              = -inf(n_modes, n_modes, n_indep);
    for m=1:n_modes
        lb(m,m,:)   = 0;
    end
    % there is no upper bound
    ub              = +inf(n_modes, n_modes, n_indep);
    % define options
    opts            = struct();
    opts.x0         = X0(:);% initial condition
    opts.maxIts     = options.n_max_iter;% maximum number of iterations 
    opts.pgtol      = options.pgtol;% tolerance for convergence
    opts.factr      = 1e1;  % see lbfgsb source code. "1e1 for high accuracy"
    opts.m          = 5;% Number of limited-memory vectors to use in the algorithm
    % objective function
    Y               = Y(:,:,:,1:Qhalf);
    C               = C(:,:,:,1:Qhalf);
    objective       = @(X) rdft2residual(X(:), Y, C, rho);
    % invoke solver
    [X,res1,info]   = lbfgsb(objective, lb(:), ub(:), opts);
    fprintf('final residual:  %10.3g\n', res1);
    disp(info);

    %% evaluate solution for J
    % unflatten
    X               = reshape(X, [n_modes n_modes n_indep]);
    J               = zeros(n_modes, n_modes, P, Q);
    for m = 1 : n_indep
        L           = tril(X(:,:,m), 0) + 1i*triu(X(:,:,m), 1).';
        LL          = L*L';
        J(:,:,pqpairs(m,1)) = LL;
        J(:,:,pqpairs(m,2)) = conj(LL);
    end

    %% evaluate solution for Y if requested
    if nargout < 2
        return;
    end
    Yhat                = zeros(n_basis, n_basis, P, Q);
    Yhat(:,:,:,1:Qhalf) = pagemtimes(C, pagemtimes(J(:,:,:,1:Qhalf), 'none', C, 'ctranspose'));
    Yhat(:,:,pqpairs(:,2)) = conj(Yhat(:,:,pqpairs(:,1)));
end
    