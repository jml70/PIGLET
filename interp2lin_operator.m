function C = interp2lin_operator(x1, x2, xi)
    % C = interp2lin_operator(x1, x2, xi)
    % define a sparse linear operator C such that
    %   y = C * f(:)
    %     = interpn(x1, x2, f, xi)
    % i.e. C represents the interpolation kernel of the data f(x1,x2) at xi
    %
    % Input:
    %   x1  coordinate axis along first dimension of f
    %   x2  coordinate axis along second dimension of f
    %   xi  locations to interpolate
    % Output:
    %   C   n_i x n_f array representing the bilinear interpolation operator
    %       where n_i = size(xi,1) and n_f = numel(f) = n_x1 * n_x2

    arguments
        x1  (1,:)   double
        x2  (1,:)   double
        xi  (2,:)   double
    end
    % define size of data
    n_x1    = length(x1);
    n_x2    = length(x2);
    n_i     = size(xi, 2);

    %% build 1D sparse interpolation operator
    % define the linear interpolation operator for the 1D functions
    %   y2 = C2*g2(x2)
    % C2 is n_i x n_x2
    [~,i,a] = interp1lin_operator(x1, xi(1,:));

    i0      = i(:,1);
    i1      = i(:,2);
    a0      = a(:,1);
    a1      = a(:,2);

    C2      = interp1lin_operator(x2, xi(2,:));

    %% generate bilinear interpolation operator
    % construct linear operators
    %   y_left = C2_0 * f(:) = f(x1(i0), xi(2,:)) 
    %   y_right= C2_1 * f(:) = f(x1(i1), xi(2,:))
    % then bilinear interpolation operator is
    %   C2_0*a0 + C2_1*a1
    [row,js,vs]= find(C2);
    C       = sparse(row, (js-1)*n_x1 + i0(row,1), vs.*a0(row,1), n_i, n_x1*n_x2) ...
            + sparse(row, (js-1)*n_x1 + i1(row,1), vs.*a1(row,1), n_i, n_x1*n_x2);


    