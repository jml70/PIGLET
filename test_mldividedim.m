%% input parameters
dim     = 1;
y_size  = [4 5 6];
A_size  = [y_size(dim) y_size(dim)+2];


%% create random matrices
y       = rand(y_size);
A       = rand(A_size);

% solve
x       = mldividen(A, y, dim);

% check A*x = y
N       = ndims(y);
order   = [dim, setdiff(1:N,dim)];
xperm   = permute(x, order);
Ax      = reshape(A*xperm(:,:), y_size(order));
Ax      = ipermute(Ax, order);

disp(norm(Ax(:)-y(:)))

