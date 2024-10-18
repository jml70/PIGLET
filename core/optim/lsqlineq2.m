function x0 = lsqlineq(CtC, Ctd, A, b)
    % x0 = lsqlineq(CtC, Ctd, A, b)
    %
    % solve linear least squares problem with equality constraint for large
    % systems using a Lagrange multiplier method. complex solutions are
    % supported.
    %
    %   minimise ||C*x - d|| subject to A*x = b
    %
    % Input:
    %   CtC         design matrix C'C
    %   Ctd         observation vector C'd
    %   A           constraint matrix
    %   b           constraint vector
    % Output:
    %   x0          solution
    arguments
        CtC         (:,:)   double
        Ctd                 double
        A           (:,:)   double
        b           (:,:)   double
    end
    n_variables  = size(CtC, 2);
    n_constraints= size(A, 1);
    n_columns    = size(Ctd, 2:ndims(Ctd));

    %% check consistency if constraints are active
    if n_constraints > 0
        assert(size(A,2) == n_variables  , 'size(A,1) must match size(CtC,2)');
        assert(size(b,1) == n_constraints, 'size(A,1) must match size(b,1)');
        assert(size(b,2) == size(Ctd,2) || size(b,2) == 1, 'b must be column vector or matrix where size(b,2) == size(Ctd,2)');
        if size(b,2) == 1
            b       = repmat(b, [1 n_columns]);
        end
    end

    %% solve using explicit formula
    % https://en.wikipedia.org/wiki/Ordinary_least_squares#Constrained_estimation
    x0          = CtC \ Ctd;
    % add constraint
    % inv(Q'*inv(C'C)*Q) = 
    ACCA        = A * (CtC \ A');
    x0          = x0 - CtC\(A'*(ACCA\(A*x0 - b)));
end