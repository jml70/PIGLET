function x = lsqminnorm_bounded(C, d, y, gamma, lb, ub)
    % x = lsqminnorm_bounded(C, d, y lb, ub)
    % 
    % solve the under-determined linear system
    %   C*x - d
    % for minimum norm of |x-y|, subject to the bound constraints
    %   lb < x < ub
    % by minimising
    %   |C*x - d|^2 + Gamma*|x - y|^2
    %
    % Input:
    %   C       M x N   matrix for equality constraints
    %   d       M x 1   equality constraint
    %   lb      N x 1   lower bound on solution
    %   ub      N x 1   upper bound on solution
    arguments
        C       (:,:)   double
        d       (:,1)   double
        y       (:,1)   double
        gamma   (1,1)   double {mustBePositive} = 1
        lb      (:,1)   double = []
        ub      (:,1)   double = []
    end
    M   = size(C,1);
    N   = size(C,2);
    assert(M<N, 'problem must be underdetermined');
    assert(size(d,1) == M, 'd must have same number of rows as C');
    assert(isempty(lb) || size(lb,1)==N, 'size of lower bound must match size of x, or use lb=[]');
    assert(isempty(ub) || size(ub,1)==N, 'size of upper bound must match size of x, or use ub=[]');

    %% solve unconstrained problem using lsqminnorm
    dx      = lsqminnorm(C, d - C*y);
    x       = y + dx;
    if isempty(lb) && isempty(ub)   
        return;
    end

    %% add in linear constraints
    if isempty(ub)
        ub      = inf(size(x));
    end
    if isempty(lb)
        lb      =-inf(size(x));
    end
    % solution with quadprog follows example from
    % Quadratic Minimization with Dense, Structured Hessian
    % https://uk.mathworks.com/help/optim/ug/quadratic-minimization-with-dense-structured-hessian.html
    x0 = x; % initial guess from unconstrained problem
    f  = -C'*d - y*gamma;
    opts = optimoptions(@quadprog, 'Algorithm', 'trust-region-reflective', 'HessianMultiplyFcn', @hmfcn, 'Display', 'final');
    x = quadprog(C, f, [], [], [], [], lb, ub, x0, opts);

    function W = hmfcn(C, Y)
        % hmfcn Hessian matrix product with dense structured Hessian
        % W = hmfcn(C, Y)
        % computes W = (I*gamma + C'C)Y where
        % Input:
        %   C       dense matrix
        %   Y       vector or matrix to be multiplied
        W = Y*gamma + C'*(C*Y);
    end
end



